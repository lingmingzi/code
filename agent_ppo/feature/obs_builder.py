#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
新版特征构建器 - 基于 特征构建方案.md

特征体系:
- Position Layer: 相对+全局位置 one-hot (125维 → 32维压缩)
- Unit Common Layer: 血量/存活/行为 (36维 → 16维压缩)
- Hero Specific: 战斗数值+技能语义 (36+6=42维)
- Soldier Specific: 兵种类型 (8维 per soldier)
- Organ Specific: 攻击目标 (8维 per tower)
- Bullet: slot_type+position (37维 per bullet)
- Global Context: 8维
"""

import math
import numpy as np
from typing import List, Tuple
from agent_ppo.feature.unpack_state_dict import (
    ActorInfo, HeroInfo, BulletInfo, SkillSlotInfo,
    ACTOR_SUB_TOWER, ACTOR_SUB_SOLDIER,
    SOLDIER_MELEE_IDS, SOLDIER_REMOTE_IDS, SOLDIER_CAR_IDS,
    RIVER_CRAB_ID,
    HERO_LUBAN, HERO_DIRENJIE,
    SKILL_CONFIG_MAP,
)
from agent_ppo.feature.feature_dim import FeatureDim


def clip(x, mn, mx):
    return max(min(x, mx), mn)


def fix(x):
    return math.floor(x) if x > 0 else math.ceil(x)


class ObsBuilder:
    """新版特征构建器"""

    # ===== Position Layer 参数 =====
    REL_POS_UNIT_SIZE = 600       # 相对位置网格大小
    REL_POS_MAX_SIZE = 24600      # 最大相对距离
    WPOS_UNIT_SIZE = 5000         # 全局位置网格大小
    WPOS_MAX_SIZE = 90000         # 全局最大范围

    # ===== Unit Common Layer 参数 =====
    HP_UNIT_SIZE = 100            # 血量离散化单位
    HP_MAX_UNITS = 25             # 血量离散格数 (对应 max_hp=2500)

    # ===== 各实体数量 =====
    SOLDIER_MAX_NUM = 4           # 每方最多取4个小兵
    BULLET_HERO_MAX = 9           # 最多取9个敌方英雄子弹
    BULLET_ORGAN_MAX = 1          # 最多取1个敌方塔子弹

    # ===== 行为状态映射 =====
    BEHAVE_MAP = {
        0: 0,   # State_Dead / 默认
        1: 1,   # State_Idle
        2: 2,   # Direction_Move
        3: 3,   # Normal_Attack
        4: 4,   # State_Revive
        5: 5,   # UseSkill_1
        6: 6,   # UseSkill_2
        7: 7,   # UseSkill_3
    }

    def __init__(self):
        self.reset()

    def reset(self):
        self.main_hero = None
        self.enemy_hero = None
        self.main_camp = 0
        self.n_frame = 0

    # ============================================================
    # Position Layer (125维 → 32维, 由模型端 MLP 压缩)
    # ============================================================

    def build_position_features(self, px: int, pz: int) -> List[float]:
        """构建位置特征 (125 维)
        - 相对位置: 43+43+1 = 87 维
        - 全局位置: 18+18+2 = 38 维
        """
        if px == 100000 or self.main_hero is None:  # UNSEEN
            return [0.0] * 125

        mx, mz = (self.main_hero.actor.location[0],
                   self.main_hero.actor.location[2])

        # === 相对位置 (87维) ===
        rel_x, rel_z = px - mx, pz - mz
        unit = self.REL_POS_UNIT_SIZE
        max_idx = self.REL_POS_MAX_SIZE / unit + 1  # 42
        max_idx = int(max_idx / 2)                  # 21

        rpos_x = int(clip(fix(rel_x / unit), -max_idx, max_idx) + max_idx)
        rpos_z = int(clip(fix(rel_z / unit), -max_idx, max_idx) + max_idx)
        rpos_dim = int(2 * max_idx + 1)             # 43

        x_rpos = [0.0] * (rpos_dim * 2 + 1)
        x_rpos[rpos_x] = 1.0
        x_rpos[rpos_z + rpos_dim] = 1.0
        dist = clip(math.dist((px, pz), (mx, mz)) / (self.REL_POS_MAX_SIZE / 2), 0.0, 1.0)
        x_rpos[-1] = dist

        # === 全局位置 (38维) ===
        unit = self.WPOS_UNIT_SIZE
        half = self.WPOS_MAX_SIZE / 2
        wpos_dim = int(self.WPOS_MAX_SIZE / unit)   # 18

        wpos_x = int(clip(math.floor((px + half) / unit), 0, wpos_dim - 1))
        wpos_z = int(clip(math.floor((pz + half) / unit), 0, wpos_dim - 1))
        wratio_x = clip((px + half) / unit - wpos_x, -1.0, 1.0)
        wratio_z = clip((pz + half) / unit - wpos_z, -1.0, 1.0)

        x_wpos = [0.0] * (wpos_dim * 2 + 2)
        x_wpos[wpos_x] = 1.0
        x_wpos[wpos_z + wpos_dim] = 1.0
        x_wpos[-2] = wratio_x
        x_wpos[-1] = wratio_z

        return x_rpos + x_wpos

    # ============================================================
    # Unit Common Layer (36维 → 16维, 由模型端 MLP 压缩)
    # ============================================================

    def build_unit_common_features(self, actor: ActorInfo) -> List[float]:
        """构建单位通用特征 (36 维)
        - hp_rate: 1
        - hp_discrete: 25
        - is_alive: 1
        - camp_match: 1
        - behav_mode: 8
        """
        feat = []

        # hp_rate
        hp_rate = actor.hp / actor.max_hp if actor.max_hp > 0 else 0.0
        feat.append(hp_rate)

        # hp_discrete (25维 one-hot)
        hp_dim = self.HP_MAX_UNITS
        x_hp_disc = [0.0] * hp_dim
        idx = min(int(math.ceil(actor.hp / self.HP_UNIT_SIZE)), hp_dim - 1)
        x_hp_disc[idx] = 1.0
        feat.extend(x_hp_disc)

        # is_alive
        feat.append(1.0 if actor.hp > 0 else 0.0)

        # camp_match
        feat.append(1.0 if actor.camp == self.main_camp else 0.0)

        # behav_mode (8维 one-hot)
        x_behave = [0.0] * 8
        b = self.BEHAVE_MAP.get(actor.behav_mode, 0)
        x_behave[min(b, 7)] = 1.0
        feat.extend(x_behave)

        return feat

    # ============================================================
    # Hero Specific Layer (42维)
    # ============================================================

    def build_hero_general_features(self, hero: HeroInfo) -> List[float]:
        """构建英雄通用特征 (36 维)"""
        a = hero.actor
        return [
            # 战斗数值 (4)
            clip(a.phy_atk / 1000.0, 0, 1),
            clip(a.phy_def / 1000.0, 0, 1),
            clip(a.mgc_atk / 1000.0, 0, 1),
            clip(a.mgc_def / 1000.0, 0, 1),
            # 速度 (2)
            clip(a.mov_spd / 600.0, 0, 1),
            clip(a.atk_spd / 200.0, 0, 1),
            # 穿透 (2)
            clip(a.phy_armor_hurt / 200.0, 0, 1),
            clip(a.mgc_armor_hurt / 200.0, 0, 1),
            # 暴击 (2)
            clip(a.crit_rate / 100.0, 0, 1),
            clip(a.crit_effe / 200.0, 0, 1),
            # 吸血 (2)
            clip(a.phy_vamp / 100.0, 0, 1),
            clip(a.mgc_vamp / 100.0, 0, 1),
            # CD/韧性 (2)
            clip(a.cd_reduce / 40.0, 0, 1),
            clip(a.ctrl_reduce / 100.0, 0, 1),
            # 回复 (2)
            clip(a.hp_recover / 200.0, 0, 1),
            clip(a.ep_recover / 50.0, 0, 1),
            # 能量 (1)
            clip(a.ep / a.max_ep, 0, 1) if a.max_ep > 0 else 0.0,
            # 等级 (1)
            clip((hero.level - 1) / 14.0, 0, 1),
            # 经验 (1)
            self._calc_exp_progress(hero),
            # 金钱 (1)
            clip(hero.money_cnt / 20000.0, 0, 1),
            # KDA (2)
            clip(hero.kill_cnt / 20.0, 0, 1),
            clip(hero.dead_cnt / 20.0, 0, 1),
            # 伤害 (2)
            clip(hero.total_hurt_to_hero / 50000.0, 0, 1),
            clip(hero.total_be_hurt_by_hero / 50000.0, 0, 1),
            # 可见 (1)
            1.0 if (a.camp_visible and a.camp_visible[0] if self.main_camp == 1 else
                     (len(a.camp_visible) > 1 and a.camp_visible[1])) else 0.0,
            # 草丛 (1)
            1.0 if hero.is_in_grass else 0.0,
            # 技能 CD/usable (8) - 4个技能槽 (普攻+技能1/2/3)
            *self._build_skill_cd_features(hero),
            # 召唤师技能 CD/usable (2)
            *self._build_summoner_features(hero),
        ]

    @staticmethod
    def _calc_exp_progress(hero: HeroInfo) -> float:
        """计算当前等级经验进度"""
        EXP_PER_LEVEL = {
            1: 160, 2: 298, 3: 446, 4: 524, 5: 613,
            6: 713, 7: 825, 8: 950, 9: 1088, 10: 1240,
            11: 1406, 12: 1585, 13: 1778, 14: 1984,
        }
        if hero.level >= 15:
            return 1.0
        max_exp = EXP_PER_LEVEL.get(hero.level, 1000)
        return clip(hero.exp / max_exp, 0.0, 1.0)

    def _build_skill_cd_features(self, hero: HeroInfo) -> List[float]:
        """构建 4 个技能槽的 CD/usable 特征 (8维)
        按 slot_type 顺序: SLOT_SKILL_0(普攻), SLOT_SKILL_1, SLOT_SKILL_2, SLOT_SKILL_3
        """
        by_slot = {0: None, 1: None, 2: None, 3: None}
        for s in hero.skill_slots:
            st = s.slot_type if isinstance(s.slot_type, int) else 0
            if st in by_slot and by_slot[st] is None:
                by_slot[st] = s

        feats = []
        for slot_idx in range(4):
            s = by_slot[slot_idx]
            if s is None:
                feats.extend([0.0, 0.0])
            else:
                cd_rate = clip(s.cooldown / s.cooldown_max, 0, 1) if s.cooldown_max > 0 else 0.0
                feats.append(cd_rate)
                feats.append(1.0 if s.usable else 0.0)
        return feats

    def _build_summoner_features(self, hero: HeroInfo) -> List[float]:
        """构建召唤师技能特征 (2维)
        召唤师技能 slot_type 为 SLOT_SKILL_4 或更高
        """
        for s in hero.skill_slots:
            st = s.slot_type if isinstance(s.slot_type, int) else 0
            if st >= 4:
                cd_rate = clip(s.cooldown / s.cooldown_max, 0, 1) if s.cooldown_max > 0 else 0.0
                return [cd_rate, 1.0 if s.usable else 0.0]
        return [0.0, 0.0]

    def build_hero_skill_status_features(self, hero: HeroInfo) -> List[float]:
        """构建英雄技能状态特征 (6维, 鲁班/狄仁杰共用)
        维度:
        0: 被动叠层率
        1: 强化普攻就绪
        2: 技能命中累计
        3: 大招激活中
        4: 大招命中
        5: 无敌/免控状态
        """
        config_id = hero.actor.config_id
        skill_cfg = SKILL_CONFIG_MAP.get(config_id, {})

        # 寻找对应技能槽
        def find_slot(cfg_id: int) -> SkillSlotInfo:
            for s in hero.skill_slots:
                if s.config_id == cfg_id:
                    return s
            return None

        feats = []

        # [0] 被动叠层率
        passive = find_slot(skill_cfg.get("passive", 0))
        if passive is not None and passive.used_times > 0:
            feats.append(min(passive.used_times / 5.0, 1.0))
        else:
            feats.append(0.0)

        # [1] 强化普攻就绪
        # 鲁班: 第5次普攻触发 或 任意技能 frame 内使用后触发
        # 狄仁杰: 每2次普攻后触发
        if config_id == HERO_LUBAN:
            any_skill_used = any(
                s.succ_used_in_frame
                for s in hero.skill_slots
                if s.config_id in (skill_cfg.get("skill1", 0), skill_cfg.get("skill2", 0), skill_cfg.get("skill3", 0))
            )
            feats.append(1.0 if (passive and passive.used_times >= 5) or any_skill_used else 0.0)
        elif config_id == HERO_DIRENJIE:
            feats.append(1.0 if (passive and passive.used_times >= 2) else 0.0)
        else:
            feats.append(0.0)

        # [2] 技能命中累计 (一技能 hitHeroTimes / usedTimes)
        skill1 = find_slot(skill_cfg.get("skill1", 0))
        if skill1 is not None and skill1.used_times > 0:
            feats.append(min(skill1.hit_hero_times / max(skill1.used_times, 1), 1.0))
        else:
            feats.append(0.0)

        # [3] 大招激活中 (鲁班三技能持续14s期间)
        if config_id == HERO_LUBAN:
            skill3 = find_slot(skill_cfg.get("skill3", 0))
            feats.append(1.0 if (skill3 and skill3.succ_used_in_frame) else 0.0)
        else:
            feats.append(0.0)

        # [4] 大招命中 (狄仁杰三技能)
        if config_id == HERO_DIRENJIE:
            skill3 = find_slot(skill_cfg.get("skill3", 0))
            if skill3 and skill3.used_times > 0:
                feats.append(min(skill3.hit_hero_times / max(skill3.used_times, 1), 1.0))
            else:
                feats.append(0.0)
        else:
            feats.append(0.0)

        # [5] 无敌/免控 (狄仁杰二技能)
        if config_id == HERO_DIRENJIE:
            skill2 = find_slot(skill_cfg.get("skill2", 0))
            feats.append(1.0 if (skill2 and skill2.succ_used_in_frame) else 0.0)
        else:
            feats.append(0.0)

        return feats

    # ============================================================
    # Soldier Specific Layer (8维 per soldier)
    # ============================================================

    def build_soldier_features(self, soldier_actor: ActorInfo, enemy_tower: ActorInfo = None) -> List[float]:
        """构建单只小兵专属特征 (8维)
        - config_id 类型: 3 (近战/远程/炮车)
        - behav_mode: 3 (State_Dead/Attack_Path/other)
        - tower_range_flag: 1
        - tower_target_flag: 1
        """
        feat = []

        # config_id 类型 (3维)
        cid = soldier_actor.config_id
        x_type = [0.0, 0.0, 0.0]
        if cid in SOLDIER_MELEE_IDS:
            x_type[0] = 1.0
        elif cid in SOLDIER_REMOTE_IDS:
            x_type[1] = 1.0
        elif cid in SOLDIER_CAR_IDS:
            x_type[2] = 1.0
        feat.extend(x_type)

        # behav_mode (3维)
        x_behave = [0.0, 0.0, 0.0]
        b = soldier_actor.behav_mode
        if b == 0:
            x_behave[0] = 1.0          # State_Dead
        elif b in (2, 3, 8):
            x_behave[1] = 1.0          # Attack_Path / Direction_Move
        else:
            x_behave[2] = 1.0          # Other
        feat.extend(x_behave)

        # tower_range / tower_target (2维)
        if enemy_tower is not None:
            tx, tz = enemy_tower.location[0], enemy_tower.location[2]
            sx, sz = soldier_actor.location[0], soldier_actor.location[2]
            in_range = math.dist((sx, sz), (tx, tz)) <= enemy_tower.attack_range
            is_target = soldier_actor.runtime_id == enemy_tower.attack_target
            feat.append(1.0 if in_range else 0.0)
            feat.append(1.0 if is_target else 0.0)
        else:
            feat.extend([0.0, 0.0])

        return feat

    # ============================================================
    # Organ Specific Layer (8维 per tower)
    # ============================================================

    def build_organ_features(self, organ_actor: ActorInfo) -> List[float]:
        """构建单座防御塔专属特征 (8维)
        - attack_target_type: 3
        - attack_target_is_me: 1
        - hp_rate: 1
        - is_alive: 1
        - belong_to_main_camp: 1
        - relative_location_x: 1
        """
        feat = []

        # attack_target_type (3维)
        target_type = [0.0, 0.0, 0.0]
        target_id = organ_actor.attack_target
        if target_id == 0:
            target_type[0] = 1.0
        elif target_id == self.main_hero.actor.runtime_id:
            target_type[1] = 1.0
        else:
            target_type[2] = 1.0      # 小兵或其他
        feat.extend(target_type)

        # attack_target_is_me (1维)
        feat.append(1.0 if target_id == self.main_hero.actor.runtime_id else 0.0)

        # hp_rate (1维)
        feat.append(clip(organ_actor.hp / organ_actor.max_hp, 0, 1) if organ_actor.max_hp > 0 else 0.0)

        # is_alive (1维)
        feat.append(1.0 if organ_actor.hp > 0 else 0.0)

        # belong_to_main_camp (1维)
        feat.append(1.0 if organ_actor.camp == self.main_camp else 0.0)

        # relative_location_x (1维) - 相对己方英雄x坐标归一化到[0,1]
        mx = self.main_hero.actor.location[0]
        rx = organ_actor.location[0]
        feat.append(clip((rx - mx + 15000) / 30000.0, 0.0, 1.0))

        return feat

    # ============================================================
    # Bullet Specific Layer (5+32=37维 per bullet)
    # ============================================================

    def build_bullet_features(self, bullet: BulletInfo) -> List[float]:
        """构建单颗子弹特征 (37维)
        - slot_type: 5 (one-hot)
        - position: 32 (压缩后, 原始125→32, 这里用简化版)
        """
        feat = []

        # slot_type (5维 one-hot: SLOT_SKILL_0~3, SLOT_SKILL_VALID)
        x_slot = [0.0] * 5
        st = bullet.slot_type
        if 0 <= st <= 4:
            x_slot[st] = 1.0
        else:
            x_slot[4] = 1.0
        feat.extend(x_slot)

        # position 简化版 (32维) - 只保留相对+全局坐标
        # 由于 Position Layer 应在模型端通过 MLP 压缩，这里直接用 125 维原始位置
        # 但为了保持维度定义一致性，我们预先展平为125维，由模型端 MLP 处理
        pos = self.build_position_features(
            bullet.actor.location[0], bullet.actor.location[2]
        )
        feat.extend(pos[:32])  # 取前32维作为简化版（实际应由 Position Encoder 处理）

        return feat

    # ============================================================
    # Global Context Layer (8维)
    # ============================================================

    def build_global_context(self) -> List[float]:
        """构建全局上下文特征 (8维)"""
        if self.main_hero is None or self.enemy_hero is None:
            return [0.0] * 8

        mh, eh = self.main_hero, self.enemy_hero
        ma, ea = mh.actor, eh.actor

        # game_progress
        gp = clip(self.n_frame / 20000.0, 0, 1)

        # kill_adv
        ka = clip((mh.kill_cnt - eh.kill_cnt) / 20.0, -1, 1)

        # money_adv
        ma_money = clip((mh.money_cnt - eh.money_cnt) / 10000.0, -1, 1)

        # hp_adv
        mhp = ma.hp / ma.max_hp if ma.max_hp > 0 else 0
        ehp = ea.hp / ea.max_hp if ea.max_hp > 0 else 0
        ha = clip(mhp - ehp, -1, 1)

        # tower_adv (延迟到 get_observation 中计算)
        ta = 0.5  # 占位，在 get_observation 中填充

        # my_tower_alive (延迟)
        mta = 0.5

        # enemy_visible
        ev = ea.camp_visible[0] if (ea.camp_visible and self.main_camp == 1) else (
            ea.camp_visible[1] if (ea.camp_visible and len(ea.camp_visible) > 1) else 0.5
        )

        # grass_flag
        gf = 1.0 if mh.is_in_grass else 0.0

        return [gp, ka, ma_money, ha, ta, mta, float(ev), gf]

    # ============================================================
    # 主入口
    # ============================================================

    def get_observation(self, observation: dict) -> list:
        """
        主入口: 从 observation dict 构建完整特征向量

        返回: List[float], 长度为 DIM_ALL (约1152维)
        """
        frame_state = observation["frame_state"]
        self.n_frame = frame_state.get("frame_no", 0)
        self.main_camp = observation.get("camp",
                                          observation.get("player_camp", 1))

        # 1. 解析英雄
        self.main_hero = None
        self.enemy_hero = None
        for hero_dict in frame_state.get("hero_states", []):
            hero = HeroInfo(hero_dict)
            if hero.actor.camp == self.main_camp:
                self.main_hero = hero
            else:
                self.enemy_hero = hero

        if self.main_hero is None or self.enemy_hero is None:
            return [0.0] * FeatureDim.DIM_ALL

        # 2. 解析 NPC
        npc_list = frame_state.get("npc_states", [])

        soldiers_main = []     # 己方小兵
        soldiers_enemy = []    # 敌方小兵
        tower_main = None      # 己方防御塔
        tower_enemy = None     # 敌方防御塔
        river_crab = None      # 河蟹

        for npc_dict in npc_list:
            actor = ActorInfo(npc_dict)
            if actor.sub_type == ACTOR_SUB_SOLDIER:
                if actor.camp == self.main_camp:
                    soldiers_main.append(actor)
                else:
                    soldiers_enemy.append(actor)
            elif actor.sub_type == ACTOR_SUB_TOWER:
                if actor.camp == self.main_camp:
                    tower_main = actor
                else:
                    tower_enemy = actor
            elif actor.config_id == RIVER_CRAB_ID:
                river_crab = actor

        # 3. 解析子弹
        bullets = frame_state.get("bullets", [])
        bullets_hero = []     # 敌方英雄子弹
        bullets_organ = []    # 敌方塔子弹

        for bullet_dict in bullets:
            b = BulletInfo(bullet_dict)
            if b.actor.camp != self.main_camp:
                if b.source_actor == self.enemy_hero.actor.runtime_id:
                    bullets_hero.append(b)
                elif tower_enemy and b.source_actor == tower_enemy.runtime_id:
                    bullets_organ.append(b)

        # 4. 按距离排序小兵
        mx, mz = self.main_hero.actor.location[0], self.main_hero.actor.location[2]
        soldiers_main.sort(key=lambda a: math.dist((a.location[0], a.location[2]), (mx, mz)))
        soldiers_enemy.sort(key=lambda a: math.dist((a.location[0], a.location[2]), (mx, mz)))
        bullets_hero.sort(key=lambda b: math.dist((b.actor.location[0], b.actor.location[2]), (mx, mz)))

        # 5. 构建特征
        features = []

        # === 己方英雄 ===
        features.extend(self.build_position_features(
            self.main_hero.actor.location[0], self.main_hero.actor.location[2]))
        features.extend(self.build_unit_common_features(self.main_hero.actor))
        features.extend(self.build_hero_general_features(self.main_hero))
        features.extend(self.build_hero_skill_status_features(self.main_hero))

        # === 敌方英雄 ===
        features.extend(self.build_position_features(
            self.enemy_hero.actor.location[0], self.enemy_hero.actor.location[2]))
        features.extend(self.build_unit_common_features(self.enemy_hero.actor))
        features.extend(self.build_hero_general_features(self.enemy_hero))
        features.extend(self.build_hero_skill_status_features(self.enemy_hero))

        # === 己方小兵 (最多4只) ===
        for i in range(self.SOLDIER_MAX_NUM):
            if i < len(soldiers_main):
                features.extend(self.build_position_features(
                    soldiers_main[i].location[0], soldiers_main[i].location[2]))
                features.extend(self.build_unit_common_features(soldiers_main[i]))
                features.extend(self.build_soldier_features(soldiers_main[i], tower_enemy))
            else:
                features.extend([0.0] * (125 + 36 + 8))

        # === 敌方小兵 (最多4只) ===
        for i in range(self.SOLDIER_MAX_NUM):
            if i < len(soldiers_enemy):
                features.extend(self.build_position_features(
                    soldiers_enemy[i].location[0], soldiers_enemy[i].location[2]))
                features.extend(self.build_unit_common_features(soldiers_enemy[i]))
                features.extend(self.build_soldier_features(soldiers_enemy[i], tower_main))
            else:
                features.extend([0.0] * (125 + 36 + 8))

        # === 己方防御塔 ===
        if tower_main is not None:
            features.extend(self.build_position_features(
                tower_main.location[0], tower_main.location[2]))
            features.extend(self.build_unit_common_features(tower_main))
            features.extend(self.build_organ_features(tower_main))
        else:
            features.extend([0.0] * (125 + 36 + 8))

        # === 敌方防御塔 ===
        if tower_enemy is not None:
            features.extend(self.build_position_features(
                tower_enemy.location[0], tower_enemy.location[2]))
            features.extend(self.build_unit_common_features(tower_enemy))
            features.extend(self.build_organ_features(tower_enemy))
        else:
            features.extend([0.0] * (125 + 36 + 8))

        # === 英雄子弹 (最多9颗) ===
        for i in range(self.BULLET_HERO_MAX):
            if i < len(bullets_hero):
                features.extend(self.build_bullet_features(bullets_hero[i]))
            else:
                features.extend([0.0] * 37)

        # === 塔子弹 (最多1颗) ===
        if len(bullets_organ) > 0:
            features.extend(self.build_bullet_features(bullets_organ[0]))
        else:
            features.extend([0.0] * 37)

        # === 河蟹 ===
        if river_crab is not None:
            features.extend(self.build_position_features(
                river_crab.location[0], river_crab.location[2]))
            features.append(1.0 if river_crab.hp > 0 else 0.0)
            features.append(clip(math.dist(
                (river_crab.location[0], river_crab.location[2]), (mx, mz)) / 30000.0, 0, 1))
        else:
            features.extend([0.0] * (125 + 2))

        # === 全局上下文 ===
        ctx = self.build_global_context()
        # 填充 tower_adv
        if tower_main is not None and tower_enemy is not None:
            mt_hp = tower_main.hp / tower_main.max_hp if tower_main.max_hp > 0 else 0
            et_hp = tower_enemy.hp / tower_enemy.max_hp if tower_enemy.max_hp > 0 else 0
            ctx[4] = clip(mt_hp - et_hp, -1, 1)
            ctx[5] = 1.0 if tower_main.hp > 0 else 0.0
        features.extend(ctx)

        return features

    def get_feature_dim(self) -> int:
        """返回当前特征向量的总维度"""
        # 手动计算与 FeatureDim.DIM_ALL 对齐
        return FeatureDim.DIM_ALL


# 预计算总维度 (验证用)
_DIM_ALL = FeatureDim.DIM_ALL  # 2601
