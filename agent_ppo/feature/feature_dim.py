#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
新版特征维度常量 - 与 obs_builder.py 配套
"""


class FeatureDim:
    """特征维度定义 (与 ObsBuilder 的输出对齐)"""
    # ===== Position Layer =====
    DIM_POSITION = 125       # 原始位置维度 (87相对+38全局)
    DIM_POSITION_ENCODED = 32  # 压缩后维度 (由 Position Encoder 处理)

    # ===== Unit Common Layer =====
    DIM_UNIT_COMMON = 36     # 原始单位通用维度
    DIM_UNIT_ENCODED = 16    # 压缩后维度

    # ===== Hero Specific =====
    DIM_HERO_GENERAL = 36    # 英雄通用特征
    DIM_HERO_SKILL = 6       # 技能状态特征
    DIM_HERO_SPECIFIC = DIM_HERO_GENERAL + DIM_HERO_SKILL  # 42
    DIM_HERO_ENCODED = 64    # Hero Encoder 输出

    # ===== Soldier =====
    DIM_SOLDIER_SPECIFIC = 8          # 小兵专属
    DIM_SOLDIER_RAW = DIM_POSITION + DIM_UNIT_COMMON + DIM_SOLDIER_SPECIFIC  # 169
    DIM_SOLDIER_ENCODED = 32

    # ===== Organ =====
    DIM_ORGAN_SPECIFIC = 8            # 防御塔专属
    DIM_ORGAN_RAW = DIM_POSITION + DIM_UNIT_COMMON + DIM_ORGAN_SPECIFIC  # 169
    DIM_ORGAN_ENCODED = 32

    # ===== Bullet =====
    DIM_BULLET = 37                   # 5(slot) + 32(position compress)
    DIM_BULLET_ENCODED = 16

    # ===== Crab =====
    DIM_CRAB = DIM_POSITION + 2       # 125 + 2 = 127
    DIM_CRAB_ENCODED = 16

    # ===== Global Context =====
    DIM_GLOBAL = 8

    # ===== 各实体 maximum pool 前数量 =====
    N_SOLDIER_PER_SIDE = 4
    N_BULLET_HERO = 9
    N_BULLET_ORGAN = 1

    # ===== 原始完整特征维度 =====
    # Hero ×2 (Position+Unit+Specific) + Soldier×8 + Organ×2 + Bullet×10 + Crab + Global
    DIM_ALL = (
        2 * (DIM_POSITION + DIM_UNIT_COMMON + DIM_HERO_SPECIFIC) +
        2 * 4 * DIM_SOLDIER_RAW +
        2 * DIM_ORGAN_RAW +
        10 * DIM_BULLET +
        DIM_CRAB +
        DIM_GLOBAL
    )
    # = 2*(125+36+42) + 8*169 + 2*169 + 10*37 + 127 + 8
    # = 2*203 + 1352 + 338 + 370 + 127 + 8
    # = 406 + 1352 + 338 + 370 + 135
    # = 2601

    # ===== 模型端 Concat 后维度 (压缩后) =====
    DIM_CONCAT = (
        2 * DIM_HERO_ENCODED +                    # 128
        2 * DIM_SOLDIER_ENCODED +                 # 64  (max-pool后)
        2 * DIM_ORGAN_ENCODED +                   # 64
        DIM_CRAB_ENCODED +                        # 16
        2 * DIM_BULLET_ENCODED +                  # 32  (max-pool后)
        DIM_GLOBAL                                 # 8
    )
    # = 128 + 64 + 64 + 16 + 32 + 8 = 312
