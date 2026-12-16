package game

import (
	"fmt"
	"strings"
)

var trainingLabels = map[string]string{"sponsors_4": "赞助商4", "marineSponsorFour": "赞助商4：选择弃牌和目标", "sponsors_1": "赞助商1", "sponsors_2": "赞助商2", "marineSponsorExchange": "赞助商1：选择行动前／后兑换", "animals_1": "动物1", "animals_2": "动物2", "animals_4": "动物4", "marine_hunter": "检查无动物手牌并选择狩猎", "marineHunter": "展示手牌证明并狩猎",
	"cards_2": "卡牌2", "cardsMode": "刨挖已完成，选择抽牌或精选",
	"cardsDraw": "逐张选择取牌来源", "animalReputation": "选择是否获得 1 声望",
	"association_4":  "协会4",
	"build_4":        "建造4：覆盖水岩",
	"constriction":   "缠绕",
	"hypnosisTarget": "催眠：锁定领先玩家", "hypnosisAction": "催眠：选择借用行动卡", "hypnosis_execute": "执行已锁定的催眠", "venomRepair": "毒费不足：修订本回合",
	"marineCleverMove": "卡牌4：已支付，选择机灵移动", "marineClever": "卡牌4：选择行动后机灵", "marine_clever": "卡牌4：行动后机灵", "cards_4": "卡牌4",
	"project_search": "项目奖励：搜寻匹配图标牌", "universitySearch": "选择是否从牌库搜索大学图标", "university_search": "动物类大学：可选搜牌", "bird": "鸟类", "predator": "食肉类", "primate": "灵长类", "herbivore": "食草类", "reptile": "爬行类", "sea_animal": "海洋类",
	"pilferTarget": "偷窃：选择并列领先者", "pilferPayment": "偷窃：由受害者选择付款", "pilfer_rank": "按当前轨道领先者执行偷窃", "pilfering_1": "偷窃1", "pilfering_2": "偷窃2",
	"extraAction": "选择额外行动", "determination": "果断", "inventive": "创造力：获得X", "expedition": "海洋科研远征：弃人物或蛙潜",
	"camouflage": "伪装：本回合忽略一次前置条件", "symbiosis": "共生：复制其他海洋动物的普通能力", "migration": "选择新特殊馆的迁入动物",
	"scavenging": "食腐：随机查看弃牌并保留1张", "peacocking": "炫耀：免费建造鸟禽馆", "glide": "滑翔：弃手牌换海洋图标奖励", "glide_reward": "滑翔：每个海洋图标选择奖励", "glideReward": "选择滑翔奖励", "scuba_dive": "蛙潜：公开翻牌并取赞助商", "scubaDive": "选择蛙潜翻出的赞助商", "monkey_gang": "猴子帮：检索首张灵长类图标牌",
	"continentReward": "选择洲区奖励", "rescueDigging": "救助站刨挖", "rescueAnimal": "选择是否救护动物", "continent_marker": "移除洲区标记", "rescue_digging": "救助站刨挖", "reputation_1": "1声望", "money_4": "4钱币", "appeal_2": "2魅力", "free_kiosk_or_pavilion": "免费贩售亭或休憩亭",
	"engineerCopy": "付费复制本次建筑", "expandEnclosure": "免费扩大标准饲养区", "archeologistBonus": "选择未覆盖地图奖励", "archeologist": "考古学家：复制未覆盖奖励", "repeat_map_bonus": "发掘场：同一奖励连续领取两次", "x_tokens": "X",
	"x_tokens_3": "3枚X", "standard_enclosure_3": "免费3格标准饲养区", "draw_cards_3": "从牌库或声望范围取3张", "multiplier_1": "给行动卡放置双重", "university_1": "领取一所大学", "partner_zoo_1": "领取一个合作动物园", "marketing": "按牌等级付钱打赞助商", "ignore_animal_requirements_3": "一次忽略3个动物前置条件", "base_project_requirement_icon_1": "一次替代1个基础保护项目条件图标", "extra_shift_1": "加班1", "posturing_3": "免费建造3个休憩亭或贩售亭", "snap_and_hand_limit_1": "精选1张并永久增加1手牌上限", "adaptation_3": "调整3张终局计分卡牌",
	"appeal_income": "按当前魅力领取收入", "kiosk_income": "按当前邻接领取贩售亭收入", "map_income": "领取地图收入",
	"shark_attack": "鲨鱼袭击", "mark": "标记展示区动物", "trade": "珊瑚交换", "digging": "刨挖", "reef_money": "珊瑚钱币", "take_card_in_range": "珊瑚取牌", "extra_shift": "加班", "cut_down": "削减", "animal_magnet": "动物吸引", "map_wave": "地图冲浪",
	"enclosure": "标准饲养区", "region_income": "当前完整分区的收入", "sawing": "锯除1个空标准饲养区",
	"store_card": "储藏1张手牌", "return_worker": "加班：收回1名协会事务员", "unlock_discard_boost": "永久解锁每回合一次弃牌增强", "upgrade_action": "升级行动卡",
	"animals": "动物", "build": "建造", "cards": "卡牌", "association": "协会", "sponsors": "赞助商",
	"worker": "解锁协会事务员", "upgrade": "升级", "partner": "合作动物园", "university": "大学", "project": "支持保护项目",
	"money": "钱币", "appeal": "魅力", "conservation": "保护点数", "reputation": "声望", "x": "X",
	"africa": "非洲", "asia": "亚洲", "europe": "欧洲", "americas": "美洲", "australia": "澳洲",
	"science": "双科研大学", "hand": "手牌上限大学",
	"snap": "精选展示区卡牌", "free_standard_2": "免费 2 格饲养区（含后续收入）",
	"income_money_5": "5 钱币收入（立即及以后每次休息）", "income_conservation_1": "1 保护点数收入（立即及以后每次休息）",
	"worker_1": "解锁 1 名协会事务员", "money_12": "12 钱币", "x_3": "3 X", "reputation_2": "2 声望",
	"money_5": "5 钱币", "money_10": "10 钱币", "x_1": "1 X", "clever_1": "机灵", "take_card_1": "取 1 张牌",
	"gain": "领取收益", "project_gain": "领取项目收益", "group": "领取项目奖励", "project_cube": "选择地图方块奖励",
	"sprint": "疾跑", "pack": "群居", "hunter": "狩猎", "clever": "机灵", "defer_clever": "登记行动后的机灵",
	"project_hunter": "项目狩猎", "reef_all": "触发全部珊瑚效果", "conservation_point": "珊瑚保护点数",
	"boost_sponsors": "推动赞助商", "boost_association": "推动协会", "boost_animal": "推动动物", "boost_card": "推动卡牌", "boost_building": "推动建造",
	"sun_bathing": "日光浴", "resistance": "抵抗", "iconic_animal": "标志性动物", "sponsor_magnet": "招商",
	"sea_animal_magnet": "海洋魅力", "snapping_1": "捕捉 1 张", "snapping_2": "捕捉 2 张", "adapt": "适应",
	"take_in_range": "从牌库或声望范围内取牌", "free_build_2": "免费建造 2 格饲养区", "break_income": "领取休息收入",
}

func trainingLabel(id string) string {
	if name, ok := abilityTerms[id]; ok {
		return name
	}
	if name, ok := buildingTerms[id]; ok {
		return name
	}
	if strings.HasPrefix(id, "animal:") {
		return trainingLabel(strings.TrimPrefix(id, "animal:")) + "大学"
	}

	if label, ok := trainingLabels[id]; ok {
		return label
	}
	return id
}

func effectLabel(e RuntimeEffect) string {
	if e.Sponsor != nil && e.Sponsor.Op == "optional_expand_standard_enclosure" {
		return "免费扩大一个标准饲养区"
	}
	if e.Sponsor != nil && e.Sponsor.Op == "optional_donate" {
		return "按当前折扣捐赠一次"
	}
	if e.Sponsor != nil && e.Sponsor.Op == "search_discard" {
		return "从弃牌堆找回一张萌宠"
	}
	if e.Sponsor != nil {
		if e.Sponsor.Op == "gain" {
			return "按当前条件获得" + trainingLabel(e.Sponsor.Resource)
		}
		if v, ok := map[string]string{"choose_and_store": "选择体型并检索首张匹配动物", "optional_spend_token_and_play_sponsor": "花1枚标记，按等级付钱打赞助商", "paired_gains": "领取保护点数并给予对手对应钱币", "choose_card_source": "声望范围取牌", "optional_build": "免费建筑", "optional_tuck_from_hand": "压手牌换魅力", "optional_move_action_card": "行动后机灵", "hire_association_worker": "解锁协会事务员", "draw_keep_discard": "抽牌并保留", "optional_sell_hand_cards": "出售手牌", "hunter": "狩猎", "gain_resources": "领取图标种类收益", "mark_display_animal": "标记展示区动物"}[e.Sponsor.Op]; ok {
			return v
		}
	}
	if e.Op == "gain" && e.Resource != "" {
		return fmt.Sprintf("%s +%d", trainingLabel(e.Resource), e.Amount)
	}
	return trainingLabel(e.Op)
}
