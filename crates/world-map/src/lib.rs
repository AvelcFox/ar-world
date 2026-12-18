//! Local sliding spatial map for AR World Core.
//!
//! Features:
//! - Multi-layer heightmap (up to 3 floor layers per `(x, z)` cell for "floor below floor").
//! - Strict static vs dynamic separation (people/cars/bikes NEVER pollute static floor layers).
//! - Simplified 2D ESDF distance-to-wall field for fast collision queries.
//! - Breadcrumb trail recording the user's verified walkable path.

pub mod voxel;
pub use voxel::{SparseVoxelMap, TsdfVoxel, VoxelKey};

use world_math::{normal_up_dot, Vec3};

pub const MAX_LAYERS_PER_CELL: usize = 3;
pub const LAYER_MERGE_HEIGHT_M: f32 = 0.25;
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.35;

/// Semantic surface type stored in the static world map.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceType {
    Unknown = 0,
    Floor = 1,
    Curb = 2,
    Stairs = 3,
    Ramp = 4,
    Wall = 5,
    Obstacle = 6,
}

/// Semantic label produced by the perception backend for a single point/pixel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticClass {
    Unknown = 0,
    Floor = 1,
    Curb = 2,
    Stairs = 3,
    Ramp = 4,
    Wall = 5,
    Obstacle = 6,
    /// Dynamic classes: excluded from the static map so they leave no ghost walls.
    Person = 100,
    Car = 101,
    Bike = 102,
}

impl SemanticClass {
    pub fn is_dynamic(self) -> bool {
        matches!(self, Self::Person | Self::Car | Self::Bike)
    }

    pub fn to_surface_type(self) -> SurfaceType {
        match self {
            Self::Floor => SurfaceType::Floor,
            Self::Curb => SurfaceType::Curb,
            Self::Stairs => SurfaceType::Stairs,
            Self::Ramp => SurfaceType::Ramp,
            Self::Wall => SurfaceType::Wall,
            Self::Obstacle => SurfaceType::Obstacle,
            _ => SurfaceType::Unknown,
        }
    }
}

/// A single surface layer inside a map cell `(x, z)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorLayer {
    pub height_m: f32,
    pub normal_x: f32,
    pub normal_y: f32,
    pub normal_z: f32,
    pub surface: SurfaceType,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Monotonic timestamp (seconds) when this layer was last reinforced.
    pub last_seen_s: f32,
}

impl Default for FloorLayer {
    fn default() -> Self {
        Self {
            height_m: 0.0,
            normal_x: 0.0,
            normal_y: 1.0,
            normal_z: 0.0,
            surface: SurfaceType::Unknown,
            confidence: 0.0,
            last_seen_s: 0.0,
        }
    }
}

/// Safe ground query result returned to external characters / engines.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorQueryResult {
    /// Whether a confident floor layer was found near the requested position.
    pub found: bool,
    /// Guaranteed minimum safe Y coordinate (characters must not sink below this).
    pub min_safe_y: f32,
    pub normal_x: f32,
    pub normal_y: f32,
    pub normal_z: f32,
    pub surface: SurfaceType,
    pub confidence: f32,
}

impl Default for FloorQueryResult {
    fn default() -> Self {
        Self {
            found: false,
            min_safe_y: 0.0,
            normal_x: 0.0,
            normal_y: 1.0,
            normal_z: 0.0,
            surface: SurfaceType::Unknown,
            confidence: 0.0,
        }
    }
}

/// Cell storing up to `MAX_LAYERS_PER_CELL` floor levels plus a wall flag and ESDF distance.
#[derive(Clone, Copy, Debug)]
pub struct WorldCell {
    pub layers: [FloorLayer; MAX_LAYERS_PER_CELL],
    pub layer_count: u8,
    pub has_wall: bool,
    /// Approximate horizontal distance in meters to the nearest static wall/obstacle cell.
    pub esdf_dist_m: f32,
}

impl Default for WorldCell {
    fn default() -> Self {
        Self {
            layers: [FloorLayer::default(); MAX_LAYERS_PER_CELL],
            layer_count: 0,
            has_wall: false,
            esdf_dist_m: f32::MAX,
        }
    }
}

impl WorldCell {
    /// Merge a static walkable/surface observation into the cell.
    /// Existing layers within `LAYER_MERGE_HEIGHT_M` are blended by confidence;
    /// distinct levels (e.g. table top, balcony, lower floor) become separate layers.
    pub fn integrate_layer(
        &mut self,
        height_m: f32,
        normal: Vec3,
        surface: SurfaceType,
        obs_confidence: f32,
        timestamp_s: f32,
    ) {
        let n = normal.normalize_or_zero();
        let n = if n.length_squared() < 1e-4 {
            Vec3::Y
        } else {
            n
        };
        let obs_conf = obs_confidence.clamp(0.01, 1.0);

        let count = self.layer_count as usize;
        for layer in self.layers.iter_mut().take(count) {
            if (layer.height_m - height_m).abs() <= LAYER_MERGE_HEIGHT_M {
                // Exponential confidence-weighted blend prevents jitter.
                let w_old = layer.confidence.max(0.05);
                let w_new = obs_conf * 0.45;
                let total = w_old + w_new;
                layer.height_m = (layer.height_m * w_old + height_m * w_new) / total;
                let blended_n = (Vec3::new(layer.normal_x, layer.normal_y, layer.normal_z) * w_old
                    + n * w_new)
                    .normalize_or_zero();
                layer.normal_x = blended_n.x;
                layer.normal_y = blended_n.y;
                layer.normal_z = blended_n.z;
                layer.confidence = (layer.confidence + obs_conf * 0.25).min(1.0);
                if surface != SurfaceType::Unknown {
                    layer.surface = surface;
                }
                layer.last_seen_s = timestamp_s;
                return;
            }
        }

        let new_layer = FloorLayer {
            height_m,
            normal_x: n.x,
            normal_y: n.y,
            normal_z: n.z,
            surface,
            confidence: (obs_conf * 0.5).min(1.0),
            last_seen_s: timestamp_s,
        };

        if count < MAX_LAYERS_PER_CELL {
            self.layers[count] = new_layer;
            self.layer_count += 1;
        } else {
            // Replace the least confident layer.
            let mut min_idx = 0;
            for i in 1..MAX_LAYERS_PER_CELL {
                if self.layers[i].confidence < self.layers[min_idx].confidence {
                    min_idx = i;
                }
            }
            if new_layer.confidence >= self.layers[min_idx].confidence {
                self.layers[min_idx] = new_layer;
            }
        }

        // Keep layers sorted from lowest height to highest height.
        let count = self.layer_count as usize;
        self.layers[..count].sort_by(|a, b| a.height_m.total_cmp(&b.height_m));
    }

    pub fn active_layers(&self) -> &[FloorLayer] {
        &self.layers[..self.layer_count as usize]
    }
}

/// Ephemeral dynamic obstacle (no long-term memory in the static grid).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicObstacle {
    pub id: u32,
    pub pos: [f32; 3],
    pub velocity: [f32; 3],
    pub radius_m: f32,
    pub height_m: f32,
    pub class_id: u8,
}

/// Verified walkable point recorded along the user's real trajectory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breadcrumb {
    pub pos: [f32; 3],
    pub timestamp_s: f32,
}

/// Observation fed into `WorldMap::integrate_observation`.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceObservation {
    pub world_pos: Vec3,
    pub world_normal: Vec3,
    pub class: SemanticClass,
    pub confidence: f32,
    pub timestamp_s: f32,
}

/// Local sliding 2.5D/multi-layer world map centered on `origin_xz`.
#[derive(Clone, Debug)]
pub struct WorldMap {
    pub resolution_m: f32,
    pub width_cells: usize,
    pub height_cells: usize,
    /// World `(x, z)` coordinate of the center of the local grid.
    pub center_xz: [f32; 2],
    cells: Vec<WorldCell>,
    dynamic_obstacles: Vec<DynamicObstacle>,
    breadcrumbs: Vec<Breadcrumb>,
    max_breadcrumbs: usize,
}

impl WorldMap {
    /// Create a local map covering `size_m x size_m` meters at `resolution_m` cell size.
    pub fn new(size_m: f32, resolution_m: f32) -> Self {
        let cells_per_side = (size_m / resolution_m).ceil().max(1.0) as usize;
        let total = cells_per_side * cells_per_side;
        Self {
            resolution_m,
            width_cells: cells_per_side,
            height_cells: cells_per_side,
            center_xz: [0.0, 0.0],
            cells: vec![WorldCell::default(); total],
            dynamic_obstacles: Vec::new(),
            breadcrumbs: Vec::new(),
            max_breadcrumbs: 256,
        }
    }

    pub fn grid_dims(&self) -> (usize, usize) {
        (self.width_cells, self.height_cells)
    }

    pub fn world_to_cell(&self, x: f32, z: f32) -> Option<(usize, usize)> {
        let half_w = self.width_cells as f32 * self.resolution_m * 0.5;
        let half_h = self.height_cells as f32 * self.resolution_m * 0.5;
        let gx = ((x - (self.center_xz[0] - half_w)) / self.resolution_m).floor() as isize;
        let gz = ((z - (self.center_xz[1] - half_h)) / self.resolution_m).floor() as isize;
        if gx >= 0
            && gz >= 0
            && (gx as usize) < self.width_cells
            && (gz as usize) < self.height_cells
        {
            Some((gx as usize, gz as usize))
        } else {
            None
        }
    }

    pub fn cell_to_world_center(&self, gx: usize, gz: usize) -> [f32; 2] {
        let half_w = self.width_cells as f32 * self.resolution_m * 0.5;
        let half_h = self.height_cells as f32 * self.resolution_m * 0.5;
        [
            self.center_xz[0] - half_w + (gx as f32 + 0.5) * self.resolution_m,
            self.center_xz[1] - half_h + (gz as f32 + 0.5) * self.resolution_m,
        ]
    }

    #[inline]
    fn idx(&self, gx: usize, gz: usize) -> usize {
        gz * self.width_cells + gx
    }

    pub fn cell(&self, gx: usize, gz: usize) -> &WorldCell {
        &self.cells[self.idx(gx, gz)]
    }

    pub fn cells(&self) -> &[WorldCell] {
        &self.cells
    }

    /// Shift the local window center by integer cell steps when the user walks away.
    /// Existing overlapping cells are preserved; newly revealed cells start empty (`Unknown`).
    pub fn recenter(&mut self, target_xz: [f32; 2]) {
        let dx_cells = ((target_xz[0] - self.center_xz[0]) / self.resolution_m).trunc() as isize;
        let dz_cells = ((target_xz[1] - self.center_xz[1]) / self.resolution_m).trunc() as isize;
        if dx_cells == 0 && dz_cells == 0 {
            return;
        }

        let mut next = vec![WorldCell::default(); self.cells.len()];
        for gz in 0..self.height_cells {
            for gx in 0..self.width_cells {
                let src_x = gx as isize + dx_cells;
                let src_z = gz as isize + dz_cells;
                if src_x >= 0
                    && src_z >= 0
                    && (src_x as usize) < self.width_cells
                    && (src_z as usize) < self.height_cells
                {
                    next[self.idx(gx, gz)] = self.cells[self.idx(src_x as usize, src_z as usize)];
                }
            }
        }

        self.cells = next;
        self.center_xz[0] += dx_cells as f32 * self.resolution_m;
        self.center_xz[1] += dz_cells as f32 * self.resolution_m;
    }

    /// Integrate a single 3D observation into the static map.
    /// Dynamic classes (`Person`, `Car`, `Bike`) are strictly ignored here.
    pub fn integrate_observation(&mut self, obs: SurfaceObservation) {
        if obs.class.is_dynamic() {
            return;
        }
        let Some((gx, gz)) = self.world_to_cell(obs.world_pos.x, obs.world_pos.z) else {
            return;
        };

        let idx = self.idx(gx, gz);
        let cell = &mut self.cells[idx];
        let up_dot = normal_up_dot(obs.world_normal);

        if matches!(obs.class, SemanticClass::Wall | SemanticClass::Obstacle) || up_dot < 0.45 {
            cell.has_wall = true;
            return;
        }

        let surface = match obs.class {
            SemanticClass::Unknown => {
                if up_dot > 0.9 {
                    SurfaceType::Floor
                } else {
                    SurfaceType::Ramp
                }
            }
            other => other.to_surface_type(),
        };

        cell.integrate_layer(
            obs.world_pos.y,
            obs.world_normal,
            surface,
            obs.confidence,
            obs.timestamp_s,
        );
    }

    /// Replace the ephemeral dynamic obstacle list for the current frame.
    pub fn set_dynamic_obstacles(&mut self, obstacles: Vec<DynamicObstacle>) {
        self.dynamic_obstacles = obstacles;
    }

    pub fn dynamic_obstacles(&self) -> &[DynamicObstacle] {
        &self.dynamic_obstacles
    }

    /// Record a user position along their real walkable trajectory (breadcrumb).
    /// Also gently anchors the floor layer directly underneath the user.
    pub fn push_breadcrumb(&mut self, foot_pos: Vec3, timestamp_s: f32) {
        if let Some(last) = self.breadcrumbs.last() {
            let dist = Vec3::from_array(last.pos).distance(foot_pos);
            if dist < 0.15 {
                return;
            }
        }
        self.breadcrumbs.push(Breadcrumb {
            pos: foot_pos.to_array(),
            timestamp_s,
        });
        if self.breadcrumbs.len() > self.max_breadcrumbs {
            let drain = self.breadcrumbs.len() - self.max_breadcrumbs;
            self.breadcrumbs.drain(0..drain);
        }

        if let Some((gx, gz)) = self.world_to_cell(foot_pos.x, foot_pos.z) {
            let idx = self.idx(gx, gz);
            self.cells[idx].integrate_layer(
                foot_pos.y,
                Vec3::Y,
                SurfaceType::Floor,
                0.9,
                timestamp_s,
            );
        }
    }

    pub fn breadcrumbs(&self) -> &[Breadcrumb] {
        &self.breadcrumbs
    }

    /// Recompute the approximate 2D ESDF (distance to nearest wall/obstacle cell)
    /// using a fast two-pass Chamfer distance transform.
    pub fn rebuild_esdf(&mut self) {
        let w = self.width_cells;
        let h = self.height_cells;
        let ortho = self.resolution_m;
        let diag = self.resolution_m * std::f32::consts::SQRT_2;
        let inf = f32::MAX * 0.25;

        for cell in &mut self.cells {
            cell.esdf_dist_m = if cell.has_wall { 0.0 } else { inf };
        }

        // Forward pass.
        for gz in 0..h {
            for gx in 0..w {
                let idx = self.idx(gx, gz);
                let mut d = self.cells[idx].esdf_dist_m;
                if gx > 0 {
                    d = d.min(self.cells[self.idx(gx - 1, gz)].esdf_dist_m + ortho);
                }
                if gz > 0 {
                    d = d.min(self.cells[self.idx(gx, gz - 1)].esdf_dist_m + ortho);
                }
                if gx > 0 && gz > 0 {
                    d = d.min(self.cells[self.idx(gx - 1, gz - 1)].esdf_dist_m + diag);
                }
                if gx + 1 < w && gz > 0 {
                    d = d.min(self.cells[self.idx(gx + 1, gz - 1)].esdf_dist_m + diag);
                }
                self.cells[idx].esdf_dist_m = d;
            }
        }

        // Backward pass.
        for gz in (0..h).rev() {
            for gx in (0..w).rev() {
                let idx = self.idx(gx, gz);
                let mut d = self.cells[idx].esdf_dist_m;
                if gx + 1 < w {
                    d = d.min(self.cells[self.idx(gx + 1, gz)].esdf_dist_m + ortho);
                }
                if gz + 1 < h {
                    d = d.min(self.cells[self.idx(gx, gz + 1)].esdf_dist_m + ortho);
                }
                if gx + 1 < w && gz + 1 < h {
                    d = d.min(self.cells[self.idx(gx + 1, gz + 1)].esdf_dist_m + diag);
                }
                if gx > 0 && gz + 1 < h {
                    d = d.min(self.cells[self.idx(gx - 1, gz + 1)].esdf_dist_m + diag);
                }
                self.cells[idx].esdf_dist_m = d;
            }
        }
    }

    /// Query the best confident floor layer near `reference_y`.
    /// Anti-fall rule: only returns `found = true` when confidence >= `min_confidence`.
    pub fn query_floor(
        &self,
        x: f32,
        z: f32,
        reference_y: f32,
        min_confidence: f32,
    ) -> FloorQueryResult {
        let Some((gx, gz)) = self.world_to_cell(x, z) else {
            return FloorQueryResult::default();
        };
        let cell = self.cell(gx, gz);
        let mut best: Option<&FloorLayer> = None;
        let mut best_dy = f32::MAX;

        for layer in cell.active_layers() {
            if layer.confidence < min_confidence {
                continue;
            }
            let dy = (layer.height_m - reference_y).abs();
            if dy < best_dy {
                best_dy = dy;
                best = Some(layer);
            }
        }

        if let Some(layer) = best {
            FloorQueryResult {
                found: true,
                min_safe_y: layer.height_m,
                normal_x: layer.normal_x,
                normal_y: layer.normal_y,
                normal_z: layer.normal_z,
                surface: layer.surface,
                confidence: layer.confidence,
            }
        } else {
            FloorQueryResult::default()
        }
    }

    /// Return all stored layers at `(x, z)` sorted lowest to highest.
    pub fn get_layers_at(&self, x: f32, z: f32) -> &[FloorLayer] {
        let Some((gx, gz)) = self.world_to_cell(x, z) else {
            return &[];
        };
        self.cell(gx, gz).active_layers()
    }

    /// Query approximate horizontal distance to the nearest static wall/obstacle.
    pub fn query_wall_distance(&self, x: f32, z: f32) -> f32 {
        let Some((gx, gz)) = self.world_to_cell(x, z) else {
            return 0.0;
        };
        self.cell(gx, gz).esdf_dist_m
    }

    /// Count how many cells currently contain at least one floor layer and how many are walls.
    pub fn stats(&self) -> (usize, usize, usize) {
        let mut floor_cells = 0;
        let mut multi_layer_cells = 0;
        let mut wall_cells = 0;
        for c in &self.cells {
            if c.layer_count > 0 {
                floor_cells += 1;
            }
            if c.layer_count > 1 {
                multi_layer_cells += 1;
            }
            if c.has_wall {
                wall_cells += 1;
            }
        }
        (floor_cells, multi_layer_cells, wall_cells)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_person_leaves_no_ghost_wall() {
        let mut map = WorldMap::new(4.0, 0.2);
        map.integrate_observation(SurfaceObservation {
            world_pos: Vec3::new(0.5, 0.0, 0.5),
            world_normal: Vec3::Y,
            class: SemanticClass::Floor,
            confidence: 0.9,
            timestamp_s: 0.0,
        });
        map.integrate_observation(SurfaceObservation {
            world_pos: Vec3::new(0.5, 1.0, 0.5),
            world_normal: Vec3::Z,
            class: SemanticClass::Person,
            confidence: 1.0,
            timestamp_s: 0.1,
        });
        map.rebuild_esdf();

        let (gx, gz) = map.world_to_cell(0.5, 0.5).unwrap();
        assert!(!map.cell(gx, gz).has_wall);
        assert!(map.query_floor(0.5, 0.5, 0.0, DEFAULT_MIN_CONFIDENCE).found);
    }

    #[test]
    fn multi_layer_keeps_floor_and_upper_surface() {
        let mut map = WorldMap::new(4.0, 0.2);
        map.integrate_observation(SurfaceObservation {
            world_pos: Vec3::new(0.0, 0.0, 0.0),
            world_normal: Vec3::Y,
            class: SemanticClass::Floor,
            confidence: 0.9,
            timestamp_s: 0.0,
        });
        map.integrate_observation(SurfaceObservation {
            world_pos: Vec3::new(0.0, 0.75, 0.0),
            world_normal: Vec3::Y,
            class: SemanticClass::Floor,
            confidence: 0.9,
            timestamp_s: 0.1,
        });

        let layers = map.get_layers_at(0.0, 0.0);
        assert_eq!(layers.len(), 2);
        assert!((layers[0].height_m - 0.0).abs() < 0.05);
        assert!((layers[1].height_m - 0.75).abs() < 0.05);

        let low = map.query_floor(0.0, 0.0, 0.05, DEFAULT_MIN_CONFIDENCE);
        let high = map.query_floor(0.0, 0.0, 0.8, DEFAULT_MIN_CONFIDENCE);
        assert!((low.min_safe_y - 0.0).abs() < 0.05);
        assert!((high.min_safe_y - 0.75).abs() < 0.05);
    }

    #[test]
    fn esdf_computes_wall_distance() {
        let mut map = WorldMap::new(4.0, 0.2);
        map.integrate_observation(SurfaceObservation {
            world_pos: Vec3::new(0.0, 1.0, 0.0),
            world_normal: Vec3::Z,
            class: SemanticClass::Wall,
            confidence: 1.0,
            timestamp_s: 0.0,
        });
        map.rebuild_esdf();

        let at_wall = map.query_wall_distance(0.0, 0.0);
        let away = map.query_wall_distance(1.0, 0.0);
        assert_eq!(at_wall, 0.0);
        assert!((away - 1.0).abs() <= 0.25);
    }

    #[test]
    fn unknown_cell_returns_not_found() {
        let map = WorldMap::new(4.0, 0.2);
        assert!(!map.query_floor(0.5, 0.5, 0.0, DEFAULT_MIN_CONFIDENCE).found);
    }
}
