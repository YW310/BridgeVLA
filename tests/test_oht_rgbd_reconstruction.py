import numpy as np

from finetune.OHT.data.rgbd_coverage import recover_rigid, recover_static, surface_links
from finetune.OHT.data.rgbd_reconstruction import build_static_scene, reconstruct
from finetune.OHT.data.shaft_composite import composite_shaft, shaft_surface
from finetune.OHT.data.static_accumulation import repeatable_background


def test_reconstructs_missing_planar_surface_without_filling_across_a_foreground():
    height, width, focal = 60, 76, 200.
    y, x = np.indices((height, width), dtype=np.float32)
    rays = np.stack(((x - width / 2) / focal, (y - height / 2) / focal, np.ones_like(x)), axis=-1)
    ground = .24 / (1 + .23 * rays[..., 0] - .12 * rays[..., 1])
    ground[:, 40:] += .047
    rng = np.random.default_rng(22)
    history = (ground + rng.normal(0, .00048, size=(4, 8, height, width))).astype(np.float32)
    current = (ground + rng.normal(0, .00048, size=ground.shape)).astype(np.float32)
    blind = np.s_[18:25, 16:23]
    opening = np.s_[29:36, 51:58]
    history[..., blind[0], blind[1]] = np.nan
    history[..., opening[0], opening[1]] = np.nan
    current[blind] = np.nan
    current[opening] = np.nan
    current[8:15, 50:59] = np.nan

    occluder = np.s_[37:52, 18:34]
    occluder_hole = np.s_[42:46, 25:28]
    current[occluder] = .17
    current[occluder_hole] = np.nan
    color = np.full((*ground.shape, 3), 135, dtype=np.float32)
    color[opening] = [40, 135, 135]
    color[occluder] = [40, 135, 135]
    static = build_static_scene(history, rays, focal)
    result = reconstruct(current, history[3], static, rays, focal, color=color)

    assert np.isnan(result.temporal_baseline[blind]).all()
    filled = result.source[blind] == 5
    assert filled.sum() >= 40
    assert np.max(np.abs(result.depth[blind][filled] - ground[blind][filled])) < .001
    assert np.isnan(result.depth[opening]).all()
    assert np.isnan(result.depth[occluder_hole]).all()
    np.testing.assert_allclose(result.depth[occluder][np.isfinite(current[occluder])], .17, atol=.0001)
    assert np.count_nonzero(result.source == 4) >= 40
    stable = np.isfinite(current) & (np.abs(current - ground) < .005)
    assert np.mean(np.abs(result.depth[stable] - ground[stable])) < .60 * np.mean(np.abs(current[stable] - ground[stable]))


def test_tool_guard_prevents_gap_filling():
    y, x = np.indices((25, 25), dtype=np.float32)
    rays = np.stack(((x - 12) / 130, (y - 12) / 130, np.ones_like(x)), axis=-1)
    past = np.full((4, 8, 25, 25), .28, dtype=np.float32)
    current = past[0, 0].copy()
    current[10:15, 10:15] = np.nan
    protect = np.isnan(current)
    static = build_static_scene(past, rays, 130)
    result = reconstruct(current, past[0], static, rays, 130, protect=protect)

    assert np.array_equal(np.isnan(result.depth), protect)
    np.testing.assert_allclose(result.depth[~protect], .28, atol=1e-6)


def test_static_extension_follows_the_measured_surface_without_crossing_depth_steps():
    y, x = np.indices((35, 41), dtype=np.float32)
    rays = np.stack(((x - 20) / 160, (y - 17) / 160, np.ones_like(x)), axis=-1)
    surface = np.where(x < 18, .2, .254).astype(np.float32)
    current = np.where(x < 8, surface, np.nan)
    tool = (x >= 11) & (y >= 23)
    past = np.repeat(surface[None], 8, axis=0)
    added = recover_static(current, np.isnan(current), past, surface, surface_links(surface, rays),
                           tool=tool, appearance_agrees=np.ones(tool.shape, dtype=bool))

    assert np.isfinite(added[10, 15])
    assert np.isnan(added[:, 18:]).all()
    assert np.isnan(added[tool]).all()
    assert np.isnan(added[:, :8]).all()


def test_rigid_extension_requires_support_on_the_actual_current_surface():
    observed = np.full((40, 50), .25, dtype=np.float32)
    history = np.repeat(observed[None], 8, axis=0)
    current = observed.copy()
    current[17:22, 24:28] = np.nan
    missing = np.isnan(current)
    rgb = np.zeros((*current.shape, 3), dtype=np.float32)
    valid, paired, agreement = recover_rigid(current, missing, history, rgb)
    np.testing.assert_array_equal(np.isfinite(valid), missing)
    assert paired == 1980 and agreement == 1

    moved = current.copy()
    moved[:, :10] -= .018
    rejected, paired, agreement = recover_rigid(moved, missing, history, rgb)
    assert paired == 1980 and agreement < .90
    assert np.isnan(rejected).all()


def test_static_history_replaces_a_near_mode_once_farther_returns_recur():
    depth = np.r_[np.full(6, .19, dtype=np.float32), np.full(6, .24, dtype=np.float32)].reshape(-1, 1, 1)
    weights = np.full(depth.shape, 12, dtype=np.uint16)
    times = np.arange(len(depth)) * 3.05
    active = np.ones((1, 1), dtype=bool)

    early, support_early = repeatable_background(depth[:6], weights[:6], times[:6], active)
    obscured, _ = repeatable_background(depth[:9], weights[:9], times[:9], active)
    late, support_late = repeatable_background(depth, weights, times, active)

    np.testing.assert_allclose(early, .19, atol=1e-6)
    assert np.isnan(obscured).all()
    np.testing.assert_allclose(late, .24, atol=1e-6)
    assert support_early[0, 0] == support_late[0, 0] == 72


def test_shaft_composite_keeps_the_hole_in_an_occluding_wheel_in_front():
    y, x = np.indices((28, 48))
    shaft = (y >= 7) & (y < 21) & (x >= 6) & (x < 44)
    depth = np.full(x.shape, .20, dtype=np.float32)
    measured = np.full_like(depth, np.nan)
    measured[7:21, 6:20] = .16
    measured[11:18, 12:17] = np.nan
    measured[14, 34] = .24
    old = measured.copy()
    old[14, 32] = .25
    restored, foreground, guarded = composite_shaft(measured, old, depth, shaft, x * .0008, np.zeros_like(depth))

    assert np.isnan(restored[14, 14]) and guarded[14, 14]
    assert foreground[10, 9] and np.isnan(restored[10, 9])
    assert restored[14, 29] == depth[14, 29]
    assert restored[14, 32] == depth[14, 32]
    assert np.isnan(restored[14, 34])


def test_shaft_selection_uses_observed_wall_and_tip_within_the_axis_extent():
    points = np.array([[[.015, .01, 0], [0, .003, 0], [.025, .01, 0], [.015, .022, 0], [.015, 0, 0]]])
    mask, _ = shaft_surface(points, np.zeros(3), np.array([1., 0, 0]), np.array([[0., 0, 0], [.020, 0, 0]]), .010)

    np.testing.assert_array_equal(mask, [[True, True, False, False, False]])
