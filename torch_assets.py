from pathlib import Path
import numpy as np
from PIL import Image

from torch_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

TORCH_SPECS = [
    ("torch",          "torch_on",           (0.46, 0.32, 0.18), (0.30, 0.31, 0.34), 225, (1.00, 0.96, 0.74), (0.98, 0.52, 0.12), True,  101),
    ("soul_torch",     "soul_torch",         (0.40, 0.28, 0.17), (0.25, 0.30, 0.34), 225, (0.80, 0.99, 1.00), (0.12, 0.74, 0.94), True,  139),
    ("redstone_torch", "redstone_torch_on",  (0.44, 0.30, 0.17), (0.42, 0.26, 0.22), 210, (1.00, 0.62, 0.54), (0.88, 0.10, 0.12), True,  173),
    ("copper_torch",   "copper_torch",       (0.43, 0.30, 0.18), (0.76, 0.44, 0.30), 238, (0.82, 1.00, 0.84), (0.18, 0.84, 0.46), True,  211),
    (None,             "redstone_torch_off", (0.42, 0.29, 0.16), (0.34, 0.22, 0.20), 190, (0.34, 0.08, 0.09), (0.22, 0.05, 0.06), False, 241),
]

CANDLE_SPECS = [
    ("candle",            (0.91, 0.79, 0.56), 301),
    ("white_candle",      (0.92, 0.92, 0.90), 313),
    ("light_gray_candle", (0.64, 0.64, 0.61), 327),
    ("gray_candle",       (0.35, 0.37, 0.39), 339),
    ("black_candle",      (0.15, 0.15, 0.18), 353),
    ("brown_candle",      (0.44, 0.27, 0.16), 367),
    ("red_candle",        (0.68, 0.17, 0.18), 379),
    ("orange_candle",     (0.88, 0.46, 0.14), 391),
    ("yellow_candle",     (0.92, 0.76, 0.20), 403),
    ("lime_candle",       (0.48, 0.76, 0.20), 419),
    ("green_candle",      (0.22, 0.46, 0.24), 431),
    ("cyan_candle",       (0.16, 0.56, 0.58), 443),
    ("light_blue_candle", (0.36, 0.68, 0.86), 457),
    ("blue_candle",       (0.20, 0.30, 0.66), 469),
    ("purple_candle",     (0.48, 0.22, 0.66), 481),
    ("magenta_candle",    (0.72, 0.24, 0.58), 493),
    ("pink_candle",       (0.88, 0.54, 0.64), 509),
]


def synthesize_torch_block_and_item_pbr(blocks_dir: Path, items_dir: Path, item_id, block_stem: str, wood_c, band_c, band_m: int, core_c, edge_c, lit: bool, seed: int, res: int = 128):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")
    xn, yn = u / 16.0, v / 16.0

    grain = fbm_2d(xn * 36.0, yn * 10.0, octaves=4, seed=seed)
    ember_n = fbm_2d(xn * 24.0, yn * 24.0, octaves=3, seed=seed + 29)

    in_shaft = (u >= 7.0) & (u < 9.0) & (v >= 6.0) & (v < 16.0)
    in_band = (u >= 6.85) & (u < 9.15) & (v >= 8.2) & (v < 9.3)
    in_head = (u >= 6.8) & (u < 9.2) & (v >= 5.6) & (v < 8.2)

    fx = (u - 8.0) / 1.55
    fy = (v - 5.2) / 1.85
    flame_r = np.sqrt(fx * fx + fy * fy) + (ember_n - 0.5) * 0.24
    in_flame = lit & (flame_r < 0.92) & (v < 6.4) & (v >= 3.3)

    mask = in_shaft | in_band | in_head | in_flame
    cyl = np.sqrt(np.clip(1.0 - ((u - 8.0) / 1.15) ** 2, 0.0, 1.0))

    char_t = np.clip((9.6 - v) / 2.2, 0.0, 1.0)
    wc = np.array(wood_c, dtype=np.float32) * (0.78 + 0.34 * grain[..., None]) * (1.0 - 0.68 * char_t[..., None])
    bc = np.array(band_c, dtype=np.float32) * (0.80 + 0.32 * ember_n[..., None])
    cc = np.array(core_c, dtype=np.float32)
    ec = np.array(edge_c, dtype=np.float32)

    head_t = np.clip(1.1 - np.sqrt(((u - 8.0) / 1.3) ** 2 + ((v - 6.7) / 1.4) ** 2) + (ember_n - 0.5) * 0.3, 0.0, 1.0)
    if lit:
        head_col = ec * (0.45 + 0.55 * head_t[..., None]) + cc * np.power(head_t, 1.8)[..., None] * 0.85
    else:
        head_col = ec * 0.65 + cc * (0.35 * head_t[..., None])

    ft = np.clip(1.0 - flame_r, 0.0, 1.0)
    flame_col = ec * (0.50 + 0.50 * ft[..., None]) + cc * np.power(ft, 1.6)[..., None] * 0.95

    rgb = np.zeros((res, res, 3), dtype=np.float32)
    rgb = np.where(in_shaft[..., None], np.clip(wc * (0.68 + 0.44 * cyl[..., None]), 0.0, 1.0), rgb)
    rgb = np.where(in_band[..., None], np.clip(bc * (0.72 + 0.42 * cyl[..., None]), 0.0, 1.0), rgb)
    rgb = np.where(in_head[..., None], np.clip(head_col, 0.0, 1.0), rgb)
    rgb = np.where(in_flame[..., None], np.clip(flame_col, 0.0, 1.0), rgb)

    h = np.where(in_shaft, 0.46 + cyl * 0.24 + grain * 0.12, 0.0)
    h = np.where(in_band, 0.72 + cyl * 0.16, h)
    h = np.where(in_head, 0.62 + ember_n * 0.18, h)
    h = np.where(in_flame, 0.50 + ft * 0.20, h)

    m_out = np.where(in_band, float(band_m), 0.0)
    e_out = np.where(in_flame, 215.0 + ft * 39.0, np.where(in_head, (185.0 + head_t * 68.0) if lit else 12.0, 0.0))
    r_out = np.where(in_band, 54.0, np.where(in_flame | (in_head & lit), 32.0, 184.0))

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(h, strength=3.9)
    mer = np.stack([
        np.clip(np.rint(m_out), 0, 255).astype(np.uint8),
        np.clip(np.rint(e_out), 0, 255).astype(np.uint8),
        np.clip(np.rint(r_out), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    save_pbr_triplet(blocks_dir, block_stem, rgba, norm, mer)

    if item_id is not None:
        save_pbr_triplet(items_dir, item_id, rgba, norm, mer)


def synthesize_candle_block_and_item_pbr(candles_block_dir: Path, items_dir: Path, item_id: str, wax_c, seed: int, res: int = 128):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")
    xn, yn = u / 16.0, v / 16.0

    wax_n = fbm_2d(xn * 12.0, yn * 12.0, octaves=4, seed=seed)
    drip = 0.5 + 0.5 * np.sin(xn * np.pi * 8.0 + wax_n * 2.5) * np.exp(-yn * 1.8)
    wc = np.array(wax_c, dtype=np.float32) * (0.86 + 0.22 * wax_n[..., None] + 0.08 * drip[..., None])

    in_wick_uv = (u < 1.0) & (v < 5.0)
    b_rgb = np.where(in_wick_uv[..., None], np.array([0.16, 0.14, 0.13], np.float32) + np.array([0.80, 0.36, 0.10], np.float32) * np.clip(1.0 - v / 2.2, 0.0, 1.0)[..., None], np.clip(wc, 0.0, 1.0))
    b_h = np.where(in_wick_uv, 0.40, 0.54 + drip * 0.16 + wax_n * 0.08)
    b_e = np.where(in_wick_uv & (v < 1.8), 185.0, 0.0)
    b_r = np.where(in_wick_uv, 210.0, 104.0 + wax_n * 26.0)

    b_rgba = np.concatenate([np.clip(np.rint(np.clip(b_rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(
        candles_block_dir, item_id,
        b_rgba,
        height_to_normal_dx(b_h, strength=3.0),
        np.stack([np.zeros((res, res), dtype=np.uint8), np.clip(np.rint(b_e), 0, 255).astype(np.uint8), np.clip(np.rint(b_r), 0, 255).astype(np.uint8), np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    )

    cx = (u - 8.0) / 2.3
    drip_len = 7.4 + 1.4 * np.cos(cx * 3.8 + seed * 0.2)
    in_pillar = (np.abs(cx) <= 1.0) & (v >= 5.5) & (v <= 14.5)
    in_drip = (np.abs(cx) <= 1.08) & (v >= 5.4) & (v <= drip_len)
    in_wick = (np.abs(u - 8.0) <= 0.42) & (v >= 3.3) & (v <= 5.6)
    in_spark = ((u - 8.0) ** 2 + ((v - 3.1) / 1.3) ** 2) <= 0.72

    imask = in_pillar | in_drip | in_wick | in_spark
    cyl = np.sqrt(np.clip(1.0 - np.minimum(cx * cx, 1.0), 0.0, 1.0))

    irgb = np.zeros((res, res, 3), dtype=np.float32)
    irgb = np.where((in_pillar | in_drip)[..., None], np.clip(wc * (0.68 + 0.42 * cyl[..., None]), 0.0, 1.0), irgb)
    irgb = np.where(in_wick[..., None], np.array([0.18, 0.15, 0.14], np.float32), irgb)
    irgb = np.where(in_spark[..., None], np.array([1.00, 0.82, 0.34], np.float32), irgb)

    ih = np.where(in_pillar, 0.48 + cyl * 0.28, 0.0)
    ih = np.where(in_drip, 0.64 + cyl * 0.24, ih)
    ih = np.where(in_wick | in_spark, 0.56, ih)

    ie = np.where(in_spark, 240.0, 0.0)
    ir = np.where(in_spark, 28.0, np.where(in_wick, 210.0, 98.0 + wax_n * 24.0))

    irgba = np.concatenate([np.clip(np.rint(irgb * 255.0), 0, 255).astype(np.uint8), np.where(imask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    save_pbr_triplet(
        items_dir, item_id,
        irgba,
        height_to_normal_dx(ih, strength=3.6),
        np.stack([np.zeros((res, res), dtype=np.uint8), np.clip(np.rint(ie), 0, 255).astype(np.uint8), np.clip(np.rint(ir), 0, 255).astype(np.uint8), np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    )


def build_3d_torches_and_candles(pack_root: Path):
    blocks_dir = pack_root / "textures" / "blocks"
    candles_block_dir = blocks_dir / "candles"
    items_dir = pack_root / "textures" / "items"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_torches"
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"

    write_json_nobom(models_dir / "mifjpn_good_torch.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_torch",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.45, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "torch_handle",
                    "parent": "root_item",
                    "pivot": [0.0, 5.0, 0.0],
                    "cubes": [
                        {"origin": [-1.0, 0.0, -1.0],   "size": [2.0, 8.8, 2.0], "uv": [0, 0]},
                        {"origin": [-1.25, 7.2, -1.25], "size": [2.5, 1.3, 2.5], "uv": [32, 0]},
                        {"origin": [-1.2, 2.2, -1.2],   "size": [2.4, 0.8, 2.4], "uv": [32, 0]},
                        {"origin": [-1.35, 8.5, -1.35], "size": [2.7, 2.3, 2.7], "uv": [0, 32]}
                    ]
                },
                {
                    "name": "flame_plume",
                    "parent": "torch_handle",
                    "pivot": [0.0, 10.8, 0.0],
                    "cubes": [
                        {"origin": [-0.95, 10.6, -0.95], "size": [1.9, 2.4, 1.9], "uv": [32, 32]},
                        {"origin": [-0.55, 12.7, -0.55], "size": [1.1, 1.7, 1.1], "uv": [32, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(models_dir / "mifjpn_good_candle.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_candle",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.35, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "candle_body",
                    "parent": "root_item",
                    "pivot": [0.0, 3.5, 0.0],
                    "cubes": [
                        {"origin": [-1.4, 0.0, -1.4],   "size": [2.8, 6.6, 2.8], "uv": [0, 0]},
                        {"origin": [-1.55, 4.8, -1.55], "size": [3.1, 1.9, 1.6], "uv": [0, 0]},
                        {"origin": [-0.25, 6.5, -0.25], "size": [0.5, 1.3, 0.5], "uv": [32, 0]}
                    ]
                },
                {
                    "name": "flame_plume",
                    "parent": "candle_body",
                    "pivot": [0.0, 7.7, 0.0],
                    "cubes": [
                        {"origin": [-0.48, 7.6, -0.48], "size": [0.96, 1.5, 0.96], "uv": [32, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(anim_dir / "mifjpn_torches_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.torch.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [2.0, -2.5, -1.7],
                        "rotation": [14.0, -22.0, -6.0],
                        "scale": 0.78
                    },
                    "flame_plume": {
                        "rotation": [
                            "math.sin(q.life_time * 540.0) * 6.5",
                            "q.life_time * 120.0",
                            "math.cos(q.life_time * 470.0) * 6.5"
                        ],
                        "scale": [
                            "1.0 + math.sin(q.life_time * 680.0) * 0.09",
                            "1.0 + math.cos(q.life_time * 790.0) * 0.14",
                            "1.0 + math.sin(q.life_time * 680.0) * 0.09"
                        ]
                    }
                }
            },
            "animation.mifjpn.torch.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.2, -1.2],
                        "rotation": [64.0, 4.0, 0.0],
                        "scale": 0.74
                    },
                    "flame_plume": {
                        "scale": [
                            "1.0 + math.sin(q.life_time * 680.0) * 0.09",
                            "1.0 + math.cos(q.life_time * 790.0) * 0.14",
                            "1.0 + math.sin(q.life_time * 680.0) * 0.09"
                        ]
                    }
                }
            },
            "animation.mifjpn.candle.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.9, -2.4, -1.6],
                        "rotation": [10.0, -24.0, -4.0],
                        "scale": 0.84
                    },
                    "flame_plume": {
                        "rotation": [
                            "math.sin(q.life_time * 610.0) * 7.5",
                            "0.0",
                            "math.cos(q.life_time * 530.0) * 7.5"
                        ],
                        "scale": [
                            "1.0 + math.sin(q.life_time * 720.0) * 0.10",
                            "1.0 + math.cos(q.life_time * 840.0) * 0.15",
                            "1.0 + math.sin(q.life_time * 720.0) * 0.10"
                        ]
                    }
                }
            },
            "animation.mifjpn.candle.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.4, -1.3],
                        "rotation": [68.0, 4.0, 0.0],
                        "scale": 0.76
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for item_id, b_stem, wc, bc, bm, cc, ec, lit, seed in TORCH_SPECS:
        synthesize_torch_block_and_item_pbr(blocks_dir, items_dir, item_id, b_stem, wc, bc, bm, cc, ec, lit, seed, res=128)
        if item_id is None:
            continue

        n_w = fbm_2d(xx * 28.0, yy * 10.0, octaves=4, seed=seed + 300)
        n_e = fbm_2d(xx * 22.0, yy * 22.0, octaves=3, seed=seed + 331)

        w_arr = np.array(wc, dtype=np.float32) * (0.78 + 0.34 * n_w[..., None])
        b_arr = np.array(bc, dtype=np.float32) * (0.80 + 0.32 * n_e[..., None])
        ember_arr = np.array(ec, dtype=np.float32) * (0.55 + 0.45 * n_e[..., None]) + np.array(cc, dtype=np.float32) * 0.35
        plume_arr = np.array(cc, dtype=np.float32) * 0.85 + np.array(ec, dtype=np.float32) * 0.30

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where(tl[..., None], np.clip(w_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(b_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(ember_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(br[..., None], np.clip(plume_arr, 0.0, 1.0), a_rgb)

        a_h = np.where(tl, 0.50 + n_w * 0.16, np.where(tr, 0.72 + n_e * 0.10, np.where(bl, 0.60 + n_e * 0.18, 0.55)))
        a_m = np.where(tr, float(bm), 0.0).astype(np.uint8)
        a_e = np.where(br, 252.0, np.where(bl, 218.0, 0.0)).astype(np.uint8)
        a_r = np.where(tr, 48.0, np.where(bl | br, 28.0, 184.0)).astype(np.uint8)

        atlas_stem = f"torch3d_{item_id}"
        save_pbr_triplet(
            ent_tex_dir, atlas_stem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.6),
            np.stack([a_m, a_e, a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_torches/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": "geometry.mifjpn.good_torch"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.torch.first_person",
                        "tp_hold": "animation.mifjpn.torch.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })

    for item_id, wax_c, seed in CANDLE_SPECS:
        synthesize_candle_block_and_item_pbr(candles_block_dir, items_dir, item_id, wax_c, seed, res=128)

        n_wx = fbm_2d(xx * 14.0, yy * 14.0, octaves=4, seed=seed + 400)
        wx_arr = np.array(wax_c, dtype=np.float32) * (0.86 + 0.22 * n_wx[..., None])
        wick_arr = np.array([0.18, 0.15, 0.14], np.float32) * (0.85 + 0.25 * n_wx[..., None])
        fl_arr = np.array([1.00, 0.88, 0.44], np.float32)

        c_rgb = np.zeros((s, s, 3), dtype=np.float32)
        c_rgb = np.where((tl | bl)[..., None], np.clip(wx_arr, 0.0, 1.0), c_rgb)
        c_rgb = np.where(tr[..., None], np.clip(wick_arr, 0.0, 1.0), c_rgb)
        c_rgb = np.where(br[..., None], fl_arr, c_rgb)

        c_h = np.where(tl | bl, 0.54 + n_wx * 0.12, 0.46)
        c_e = np.where(br, 248.0, 0.0).astype(np.uint8)
        c_r = np.where(br, 26.0, np.where(tr, 210.0, 102.0)).astype(np.uint8)

        atlas_stem = f"candle3d_{item_id}"
        save_pbr_triplet(
            ent_tex_dir, atlas_stem,
            np.concatenate([np.clip(np.rint(c_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(c_h, strength=3.0),
            np.stack([np.zeros((s, s), dtype=np.uint8), c_e, c_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_torches/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": "geometry.mifjpn.good_candle"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.candle.first_person",
                        "tp_hold": "animation.mifjpn.candle.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.05, 0.05, 0.09], np.float32) * (1.0 - np.clip(r * 0.54, 0.0, 0.72))[..., None]
        + np.array([0.54, 0.24, 0.08], np.float32) * np.exp(-((xx + 0.10) ** 2 + yy ** 2) * 2.3)[..., None] * 0.62
        + np.array([0.08, 0.48, 0.62], np.float32) * np.exp(-((xx - 0.35) ** 2 + yy ** 2) * 2.8)[..., None] * 0.50
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.96, 0.62, 0.20], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("soul_torch.png",      16.0, 88,  2, 22),
        ("redstone_torch.png", -16.0, 88, 38, 22),
        ("torch.png",            0.0, 98, 15, 14),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)