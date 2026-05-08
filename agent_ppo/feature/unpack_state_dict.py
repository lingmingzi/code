#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
轻量级数据解包器 - 将原始 flat dict 映射为结构化类

基于 2026 年新版数据协议:
- 字段扁平化: hero["camp"], hero["hp"], hero["location"]["x"]
- camp 为 int: 1=蓝方, 2=红方
- sub_type 为 int 枚举值
"""

from typing import List, Optional


# ===== ActorType 枚举 (int) =====
ACTOR_TYPE_HERO = 0
ACTOR_TYPE_MONSTER = 1
ACTOR_TYPE_ORGAN = 2
ACTOR_TYPE_BULLET = 3
ACTOR_TYPE_SHENFU = 4

# ===== ActorSubType 枚举 (int) =====
ACTOR_SUB_SOLDIER = 11
ACTOR_SUB_TOWER = 21
ACTOR_SUB_TOWER_SPRING = 22
ACTOR_SUB_CRYSTAL = 23


class ActorInfo:
    """通用 actor 信息 (Hero/NPC/Bullet 共用)"""
    __slots__ = (
        "config_id", "runtime_id", "actor_type", "sub_type", "camp",
        "behav_mode", "location", "forward",
        "hp", "max_hp", "ep", "max_ep",
        "attack_range", "attack_target",
        "phy_atk", "phy_def", "mgc_atk", "mgc_def",
        "mov_spd", "atk_spd",
        "hp_recover", "ep_recover",
        "phy_armor_hurt", "mgc_armor_hurt",
        "crit_rate", "crit_effe",
        "phy_vamp", "mgc_vamp",
        "cd_reduce", "ctrl_reduce",
        "camp_visible", "sight_area",
        "kill_income",
    )

    def __init__(self, state_dict: dict):
        self.config_id = state_dict.get("config_id", 0)
        self.runtime_id = state_dict.get("runtime_id", 0)
        self.actor_type = state_dict.get("actor_type", 0)
        self.sub_type = state_dict.get("sub_type", 0)
        self.camp = state_dict.get("camp", 0)
        self.behav_mode = state_dict.get("behav_mode", 0)

        loc = state_dict.get("location", {})
        self.location = (loc.get("x", 0), loc.get("y", 0), loc.get("z", 0))

        fwd = state_dict.get("forward", {})
        self.forward = (fwd.get("x", 0), fwd.get("y", 0), fwd.get("z", 0))

        self.hp = state_dict.get("hp", 0)
        self.max_hp = state_dict.get("max_hp", 0)
        self.ep = state_dict.get("ep", 0)
        self.max_ep = state_dict.get("max_ep", 0)

        self.attack_range = state_dict.get("attack_range", 0)
        self.attack_target = state_dict.get("attack_target", 0)

        self.phy_atk = state_dict.get("phy_atk", 0)
        self.phy_def = state_dict.get("phy_def", 0)
        self.mgc_atk = state_dict.get("mgc_atk", 0)
        self.mgc_def = state_dict.get("mgc_def", 0)
        self.mov_spd = state_dict.get("mov_spd", 0)
        self.atk_spd = state_dict.get("atk_spd", 0)
        self.hp_recover = state_dict.get("hp_recover", 0)
        self.ep_recover = state_dict.get("ep_recover", 0)
        self.phy_armor_hurt = state_dict.get("phy_armor_hurt", 0)
        self.mgc_armor_hurt = state_dict.get("mgc_armor_hurt", 0)
        self.crit_rate = state_dict.get("crit_rate", 0)
        self.crit_effe = state_dict.get("crit_effe", 0)
        self.phy_vamp = state_dict.get("phy_vamp", 0)
        self.mgc_vamp = state_dict.get("mgc_vamp", 0)
        self.cd_reduce = state_dict.get("cd_reduce", 0)
        self.ctrl_reduce = state_dict.get("ctrl_reduce", 0)

        cv = state_dict.get("camp_visible", [])
        self.camp_visible = cv if cv else []
        self.sight_area = state_dict.get("sight_area", 0)
        self.kill_income = state_dict.get("kill_income", 0)


class SkillSlotInfo:
    """技能槽信息"""
    __slots__ = (
        "config_id", "slot_type", "level", "usable",
        "cooldown", "cooldown_max", "used_times",
        "hit_hero_times", "succ_used_in_frame",
    )

    def __init__(self, slot_dict: dict):
        self.config_id = slot_dict.get("configId", 0)
        self.slot_type = slot_dict.get("slot_type", 0)
        self.level = slot_dict.get("level", 0)
        self.usable = slot_dict.get("usable", False)
        self.cooldown = slot_dict.get("cooldown", 0)
        self.cooldown_max = slot_dict.get("cooldown_max", 0)
        self.used_times = slot_dict.get("usedTimes", 0)
        self.hit_hero_times = slot_dict.get("hitHeroTimes", 0)
        self.succ_used_in_frame = slot_dict.get("succUsedInFrame", 0)


class HeroInfo:
    """英雄完整信息"""
    __slots__ = (
        "actor", "skill_slots", "level", "exp", "money",
        "money_cnt", "kill_cnt", "dead_cnt", "assist_cnt",
        "total_hurt", "total_hurt_to_hero", "total_be_hurt_by_hero",
        "is_in_grass", "revive_time", "equip_state", "buff_state",
        "take_hurt_infos", "real_cmd",
    )

    def __init__(self, hero_dict: dict):
        self.actor = ActorInfo(hero_dict)

        skill_state = hero_dict.get("skill_state", {})
        self.skill_slots = [
            SkillSlotInfo(s) for s in skill_state.get("slot_states", [])
        ]

        self.level = hero_dict.get("level", 1)
        self.exp = hero_dict.get("exp", 0)
        self.money = hero_dict.get("money", 0)
        self.money_cnt = hero_dict.get("money_cnt", 0)
        self.kill_cnt = hero_dict.get("kill_cnt", 0)
        self.dead_cnt = hero_dict.get("dead_cnt", 0)
        self.assist_cnt = hero_dict.get("assist_cnt", 0)
        self.total_hurt = hero_dict.get("total_hurt", 0)
        self.total_hurt_to_hero = hero_dict.get("total_hurt_to_hero", 0)
        self.total_be_hurt_by_hero = hero_dict.get("total_be_hurt_by_hero", 0)
        self.is_in_grass = hero_dict.get("is_in_grass", False)
        self.revive_time = hero_dict.get("revive_time", 0)
        self.equip_state = hero_dict.get("equip_state", {})
        self.buff_state = hero_dict.get("buff_state", {})
        self.take_hurt_infos = hero_dict.get("take_hurt_infos", [])
        self.real_cmd = hero_dict.get("real_cmd", [])


class BulletInfo:
    """子弹信息"""
    __slots__ = ("actor", "source_actor", "slot_type", "skill_id")

    def __init__(self, bullet_dict: dict):
        self.actor = ActorInfo(bullet_dict)
        self.source_actor = bullet_dict.get("source_actor", 0)
        self.slot_type = bullet_dict.get("slot_type", 0)
        self.skill_id = bullet_dict.get("skill_id", 0)


# ===== 技能语义编码常量 =====

# 英雄配置ID
HERO_LUBAN = 112      # 鲁班七号
HERO_DIRENJIE = 133   # 狄仁杰

# 技能 config_id 映射
SKILL_CONFIG_MAP = {
    HERO_LUBAN: {
        "passive": 11200,
        "skill1": 11210,
        "skill2": 11220,
        "skill3": 11230,
    },
    HERO_DIRENJIE: {
        "passive": 13300,
        "skill1": 13310,
        "skill2": 13320,
        "skill3": 13330,
    },
}

# 小兵 config_id 分类
SOLDIER_MELEE_IDS = {6801, 6804}    # 近战小兵
SOLDIER_REMOTE_IDS = {6800, 6803}   # 远程小兵
SOLDIER_CAR_IDS = {6802, 6805}      # 炮车

# 河蟹 config_id
RIVER_CRAB_ID = 6827
