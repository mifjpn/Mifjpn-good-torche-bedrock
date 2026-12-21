# Mifjpn 3D Torches & Beeswax Candles PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_Edition-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Torches](https://img.shields.io/badge/3D_Attachables-4_Torches_%2B_17_Beeswax_Candles-ea580c?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **Flickering 3D Handheld Torches (Standard, Soul, Redstone, Copper), 17 Molded Beeswax 3D Candles & 128x128 Emissive Block/Item PBR (`Mifjpn-Good-Torches-Bedrock.mcpack`)** engineered from scratch for **Minecraft Bedrock Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像や第三者アセットを使用せず、**松明4種（通常・魂・レッドストーン・銅の松明）と全17色の蜜蝋ろうそく（計21アイテム）の統合版ネイティブ 3D Attachable（先端炎コアの微細ゆらぎアニメーション付き）**、および設置ブロック・インベントリ用の 128x128 炭化木柄・鍛鉄／銅金具・高輝度残り火・蜜蝋 PBR 一式を `NumPy` + `Pillow` から自動合成するパック（MITライセンス）です。

---

## Key Features / 技術仕様

* **4 Flickering 3D Handheld Torches + 17 Molded 3D Beeswax Candles (`attachables/*.attachable.json`)**
  * Full 3D first-person & third-person handheld torches (`torch`, `soul_torch`, `redstone_torch`, `copper_torch`) with metal sconce bands and animated 3D `flame_plume` turbulence, plus all 17 candles (`candle` + 16 dyed variants) with asymmetric wax drip ridges.
* **128x128 Charred Timber, Sconce Metal, Glowing Ember & Beeswax Block/Item PBR**
  * Covers `textures/blocks/torch_on`, `soul_torch`, `redstone_torch_on`, `redstone_torch_off`, `copper_torch`, and `textures/blocks/candles/*` with DirectX (`-Y`) normal maps and high-radiance emissive cores (`E=185..254`).

---

## License

MIT License