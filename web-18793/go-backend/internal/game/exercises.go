package game

import (
	"fmt"
	"strings"
)

type ExerciseInfo struct {
	SuggestedExtraCells []Hex  `json:"suggestedExtraCells,omitempty"`
	Mode                string `json:"mode,omitempty"`
	SuggestedSlots      []int  `json:"suggestedSlots,omitempty"`
	SuggestedCells      []Hex  `json:"suggestedCells,omitempty"`
	Action              string `json:"action,omitempty"`
	ID                  string `json:"id"`
	Title               string `json:"title"`
	Set                 string `json:"set"`
	Description         string `json:"description"`
	Goal                string `json:"goal"`
}

func Exercises() []ExerciseInfo {
	return []ExerciseInfo{
		{ID: "marine-sponsors-1-money", Action: "sponsors", Set: "marine", Title: "赞助商1：先兑换，再付公共槽费", Description: "赞助商1 II强度4，0钱币、1枚X；公共第1槽208科研图书馆。", Goal: "先把1枚X换5钱，再付1钱打208。自身科研触发2钱，另获1魅力；结束主行动时不能再兑换。最后6钱、0X。"},
		{ID: "marine-sponsors-1-range", Action: "sponsors", Set: "marine", Title: "赞助商1：前置声望打开新槽位", Description: "赞助商1 II强度2，20钱币、1枚X、声望3；公共第3槽223科研机构。", Goal: "主行动前用1枚X换1声望，达到4后才可从第3槽付3钱打223。等级3正好用完预算；最后17钱、0X、声望4。"},
		{ID: "marine-sponsors-1-after", Action: "sponsors", Set: "marine", Title: "赞助商1：收入到手，后置兑换", Description: "赞助商1 I强度5，0钱币、0X；选择收入方式。", Goal: "前窗不能预支5钱。保留兑换，主行动获得5钱、休息推进5；再用5钱换1枚X，之后才滑动赞助商卡。最后0钱、1X。", Mode: "money"},
		{ID: "marine-sponsors-1-repeat", Action: "sponsors", Set: "marine", Title: "赞助商1：第一次的新X增强第二次", Description: "赞助商1 II强度2，10钱币、0X，有1枚双重；两次都选收入。", Goal: "第一执行保留到后窗：收入4钱后付5钱换1X，余9钱；第二执行用此X增强为3，收入6钱后付5钱换1声望。最后10钱、0X、声望1、休息5，整组只滑动一次。", Mode: "money"},
		{ID: "marine-sponsors-2-income", Action: "sponsors", Set: "marine", Title: "赞助商2 I：收入加成不推进额外休息", Description: "赞助商2 I强度5，20钱币，选择收入方式。", Goal: "常规收入5钱，赞助商2首次收入额外加3钱；休息只推进原强度5。最后28钱币。正式休息收入不属于这次行动的加成窗口。", Mode: "money"},
		{ID: "marine-sponsors-2-repeat", Action: "sponsors", Set: "marine", Title: "赞助商2 II：双重两次分别加钱", Description: "赞助商2 II强度2，20钱币，有1枚双重。", Goal: "每次选择收入，各得4钱及额外5钱；每次仅推进2格休息。第二执行重新拥有一次加钱额度，最后38钱、休息4，整组滑动一次。", Mode: "money"},
		{ID: "marine-sponsors-2-chain", Action: "sponsors", Set: "marine", Title: "赞助商2：首次触发收入支付下一张", Description: "赞助商2 II强度5，0钱、声望2；已有208，手持223，公共第2槽205。", Goal: "打223两枚科研分别触发208的2钱，首次再加5，共9钱。然后付第2槽2钱打205，再触发2钱但不重复加5。最后9钱、声望4、保护点数1。"},
		{ID: "marine-sponsors-2-zero", Action: "sponsors", Set: "marine", Title: "赞助商2：零收入不触发加成", Description: "赞助商2 I强度5，20钱、声望3，手持228小动物计划，园内没有动物。", Goal: "228按当前小动物数量结算为0钱，不能因此领取赞助商2额外3钱。最后仍是20钱，228留在园内。"},
		{ID: "marine-sponsors-2-nested", Action: "sponsors", Set: "marine", Title: "赞助商2：内嵌打牌共用一次额度", Description: "赞助商2 II强度5，20钱，已有208，手持253霍加狓厩舍和223。", Goal: "放置253建筑，花其1枚标记并支付3钱打223。两枚科研产生2钱、2钱，赞助商2只额外加5钱；嵌套不会新开赞助商行动。最后26钱、253余2枚标记。", SuggestedCells: []Hex{{0, 2}, {1, 2}, {2, 1}, {3, 1}}},
		{ID: "marine-animals-1-i", Action: "animals", Set: "marine", Title: "动物1 I：只打一只，忽略一个前置", Description: "动物1 I强度5，20钱币，手持420和419；没有欧洲图标，两只动物的空饲养区已备好。", Goal: "开启单只模式，为420忽略欧洲前置，仍付4钱。其狩猎1翻到201，非动物弃置；只获420印刷3魅力，最后16钱。419留在手中，不能再当第二只打出。"},
		{ID: "marine-animals-1-ii", Action: "animals", Set: "marine", Title: "动物1 II：强度3即可选单只豁免", Description: "动物1 II强度3，20钱币，手持420和419；没有欧洲图标。", Goal: "用单只模式忽略420的欧洲前置，正常支付4钱，狩猎1翻出201并弃置。最后16钱、3魅力，419仍在手中；II的起始声望须强度5，本题没有。"},
		{ID: "marine-animals-2-proof", Action: "animals", Set: "marine", Title: "动物2 I：公开手牌证明，再狩猎4", Description: "动物2 I强度2，20钱币；手持486与201，有邻岩1格空饲养区。牌库顶417、223、405、550。", Goal: "付4钱安置486并领取2魅力，滑动动物卡后展示剩余201，狩猎4选择417。其余3张弃置，550冲浪不触发；最终16钱，手牌201与417，其他人只看到主动展示的证明和公开狩猎候选。"},
		{ID: "marine-animals-2-empty", Action: "animals", Set: "marine", Title: "动物2 II：空手狩猎6，无动物全弃", Description: "动物2 II强度2，20钱币，手中仅486；牌库顶6张均为赞助商。", Goal: "付4钱安置486并领2魅力。空手符合证明条件，滑动后选择狩猎6；6张全弃，不能拿赞助商。终局计分卡牌不用展示，最后16钱、空手牌。"},
		{ID: "marine-animals-2-immediate", Action: "animals", Set: "marine", Title: "动物2：先结算即时狩猎，再查手牌", Description: "动物2 I强度2，20钱币、欧洲合作动物园，手持420；牌库顶417、223、405、550、201。", Goal: "合作动物园减3钱，付1钱打420。先做420的狩猎1拿417，再结束动作；此时已有动物手牌，不能再狩猎4。最后19钱、3魅力，牌库只减少417。"},
		{ID: "marine-animals-4-mark", Action: "animals", Set: "marine", Title: "动物4 I：滑动后标记范围外的动物", Description: "动物4 I强度2，20钱币，声望0，手持486；公共第6槽是405。", Goal: "付4钱安置486，领2魅力并正常滑动动物卡后，可标记第6槽405。标记不受声望范围限制，不会立即拿牌或给钱；最后16钱，405仍在展示区。"},
		{ID: "marine-animals-4-chain", Action: "animals", Set: "marine", Title: "动物4 II：自标奖励帮助下一只", Description: "动物4 II强度3，20钱币、声望3，空手；第2槽486由你标记，第3槽419无标记。两只动物空饲养区均已备好。", Goal: "先从第2槽付6钱打486，再因标记得2钱、因动物4 II得1声望。声望4开放第3槽；付8钱打419。两只共5魅力、最后8钱。滑牌后标记第6槽405，419推动可跳过；不能预支第一张的标记钱或声望。"},
		{ID: "marine-build-1-first", Action: "build", Set: "marine", Title: "建造1 I：先建额外休憩亭", Description: "建造1 I强度1，20钱币；本题两处相邻空地都能放休憩亭。", Goal: "先付3钱建额外休憩亭，再付2钱建常规休憩亭。额外亭不占强度，也不占I面的一栋额度；两亭各加1魅力，最后15钱币。当前训练规则允许只建额外亭后结束；本题目标仍为完成两栋。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{0, 3}}},
		{ID: "marine-build-1-last", Action: "build", Set: "marine", Title: "建造1 II：强度用尽还能加亭", Description: "建造1 II强度1，20钱币；先在左侧建一座常规休憩亭。", Goal: "常规休憩亭付2钱、用完1强度，再付2钱建额外休憩亭。两者不受II面的重复种类限制，最后16钱币、2魅力；额外亭可选择放弃。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{0, 3}}},
		{ID: "marine-build-2-distance", Action: "build", Set: "marine", Title: "建造2 I：额外贩售亭也要留间隔", Description: "建造2 I强度1，20钱币；已有三座饲养区连接左右两个目标位置。", Goal: "先付2钱在0,2建常规贩售亭，再付3钱在3,0建额外贩售亭，两者六角距离3。距离2仍非法；贩售亭此时不直接给收入，最后15钱币。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{3, 0}}},
		{ID: "marine-build-2-first", Action: "build", Set: "marine", Title: "建造2 II：额外额度与常规额度分开", Description: "建造2 II强度1，20钱币；已有三座饲养区，两个目标亭位置相距3格。", Goal: "先付2钱建额外贩售亭，再付2钱建常规贩售亭。额外亭不占强度和常规种类额度；逐栋完成奖励后才继续，最后16钱币。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{3, 0}}},
		{ID: "marine-association-1-partner", Action: "association", Set: "marine", Title: "协会1：取得第二枚同洲合作动物园", Description: "协会1 I槽5，已有1枚非洲合作动物园；协会板图上与板外均有非洲园。", Goal: "从板外取得第二枚非洲园，板上那枚保留。发展奖励按实体数计算，第二枚照常升级行动卡；今后每枚非洲图标的动物享受6钱折扣。"},
		{ID: "marine-association-1-university", Action: "association", Set: "marine", Title: "协会1 II：重复科研大学", Description: "协会1 II槽5，已有1所双科研大学。", Goal: "从板外再取一所双科研大学，科研合计4；第二所大学触发升级。两所扩展手牌大学不会把手牌上限重复增加。I面不允许重复大学。"},
		{ID: "marine-association-1-animal", Action: "association", Set: "marine", Title: "协会1 II：第二所动物类大学", Description: "已有灵长类大学；通用大学指示牌本轮已被对手取走。", Goal: "仍可从板外取得鸟类大学。可选择搜牌或跳过；直接取得具体板块，不再拿通用指示牌。每种动物大学仍全局只有一枚。"},
		{ID: "marine-association-1-reserve", Action: "association", Set: "marine", Title: "协会1 II：板外耗尽不能借板上", Description: "已有3枚非洲合作动物园；第4枚留在协会板图上，板外非洲园为0；当前2保护点数。", Goal: "非洲园不在本任务可选项。改取板外亚洲园后共4枚合作动物园，按地图0第四槽再获2保护点数，最后4保护点数；板上非洲园仍保留。"},
		{ID: "marine-association-4-determination", Action: "association", Set: "marine", Title: "协会4 I：无人可派也能果断", Description: "协会4 I在槽5；全部协会事务员已派出，20钱币。", Goal: "开始后选择改用果断。先将协会卡滑至1，再执行一次行动；追加赞助商收入读取滑动后的强度5，最终25钱币。本题只有一个回合。"},
		{ID: "marine-association-4-ordinary", Action: "association", Set: "marine", Title: "协会4 I：派工与果断二选一", Description: "协会4 I在槽5，有1名可用协会事务员，声望0。", Goal: "选择声望任务，派1名协会事务员获得2声望；本行动随后正常滑动并结束，不再附送果断。"},
		{ID: "marine-association-4-card", Action: "association", Set: "marine", Title: "协会4 II：以取牌代替捐赠", Description: "协会4 II在槽5，0钱币、声望0；第2槽538被对手标记。", Goal: "先派工取得2声望，再结束任务并选择取牌。现在可免费拿第2槽538，对手因标记获得2钱；不能再派工或捐赠。取得冲浪牌本身不推进休息。"},
		{ID: "marine-association-4-repeat", Action: "association", Set: "marine", Title: "协会4 II：双重各有一次取牌", Description: "协会4 II槽5，1枚双重、4名可用协会事务员、20钱币。", Goal: "首次做声望任务后取第2槽538；展示区不立即补齐。再次执行选择合作动物园，再从牌库取417。最后仅滑动一次，回合只结束一次。"},
		{ID: "marine-build-3-size", Action: "build", Set: "marine", Title: "建造3 I：强度1能建2格", Description: "建造3 I在强度1，20钱币；目标为左侧两格陆地。", Goal: "额度为强度+1，但牌本身仍在槽1；建一栋2格标准饲养区，正常付4钱币。I面即使有剩余额度也只能建一栋。", SuggestedCells: []Hex{{0, 2}, {0, 3}}},
		{ID: "marine-build-3-duplicate", Action: "build", Set: "marine", Title: "建造3 II：两栋同尺寸标准饲养区", Description: "建造3 II在强度1，20钱币；先建0,2，再建相邻0,3。", Goal: "总额度2，逐栋各付2钱币，允许重复1格标准饲养区。第二栋须等第一栋完全结算，不能把重复许可用于两座休憩亭或两座同类特殊馆。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{0, 3}}},
		{ID: "marine-build-4-paid", Action: "build", Set: "marine", Title: "建造4 I：盖水域先多付2钱", Description: "建造4 I强度1，20钱币；左上0,0为水域。", Goal: "1格饲养区正常2钱，加覆盖水域2钱，共先付4，最后16钱币。覆盖后这格不再提供露天水域邻接。", SuggestedCells: []Hex{{0, 0}}},
		{ID: "marine-build-4-reward", Action: "build", Set: "marine", Title: "建造4 II：先付2钱，再领2钱", Description: "建造4 II强度1，20钱币；左上0,0为水域。", Goal: "先正常支付2钱放1格饲养区，再领取覆盖水域的2钱，最终20。不能用尚未领取的奖励支付该建筑，整次执行最多覆盖一格水或岩。", SuggestedCells: []Hex{{0, 0}}},
		{ID: "constriction-place", Action: "animals", Set: "base", Title: "缠绕：两条轨领先，各放一枚", Description: "你有20钱币、双科研大学和483红尾蚺，2格空饲养区；对手5魅力、1保护点数。", Goal: "支付16钱，先结算缠绕再领7魅力：对手的第4、5槽各放一枚。若先领7魅力，则对手只有保护点数领先，只放第5槽。"},
		{ID: "constriction-repeat", Action: "sponsors", Set: "base", Mode: "money", Title: "缠绕：双重每次减2，最后才移除", Description: "赞助商I在槽5，有缠绕和1枚双重；20钱币、2枚X。", Goal: "第一次不加X，强度3收入3；第二次用2枚X，强度5收入5。两次全部完成后才移牌并去掉缠绕，最终28钱币、休息8。"},
		{ID: "constriction-x", Action: "sponsors", Set: "base", Mode: "x", Title: "缠绕：负强度仍可合法取X", Description: "赞助商I在槽1，有缠绕，当前显示强度为−1；20钱币、4枚X。", Goal: "选择取X，不执行赞助商牌面，取得第5枚X并移除本牌缠绕；钱与休息不变。已有5枚X时不能空取来解除。"},
		{ID: "marine-cards-1", Action: "cards", Set: "marine", Title: "卡牌1：抽牌数量不变，无行动弃牌", Description: "卡牌1 I强度5，空手牌；牌库顶417、405、419，20钱币。", Goal: "推进2格休息，抽3张全部保留。变体只免本行动的弃牌，不能免休息手牌上限；卡牌行动滑到1。"},
		{ID: "marine-cards-3-low", Action: "cards", Set: "marine", Mode: "snap", SuggestedSlots: []int{5}, Title: "卡牌3：I面强度3即可捕捉", Description: "卡牌3 I强度3、声望0；第6槽为538狮子鱼。", Goal: "捕捉第6槽538，无视声望范围；推进2格休息，无弃牌，取得卡上的冲浪不会因此触发。"},
		{ID: "marine-cards-3-double", Action: "cards", Set: "marine", Mode: "snap", SuggestedSlots: []int{1, 5}, Title: "卡牌3 II：抓两张，中途不补列", Description: "卡牌3 II强度5、声望0；第2槽223、第6槽538。", Goal: "本次捕捉同时选原有第2和第6槽。两次之间不补列，两张都入手；直到完整回合结束才正常补列。"},
		{ID: "marine-cards-4-paid", Action: "cards", Set: "marine", Title: "卡牌4 I：弃牌、滑动，然后付钱机灵", Description: "卡牌4 I强度3，20钱币；牌库顶417和405。", Goal: "先抽2弃1，再将卡牌行动正常移至1；此后可支付2钱把赞助商移至1，最终18钱币。机灵不执行赞助商行动。"},
		{ID: "marine-cards-4-repeat", Action: "cards", Set: "marine", Title: "卡牌4：双重的机灵全部等最后滑动", Description: "卡牌4 I强度2，上有1枚双重，20钱币；牌库顶417、405。", Goal: "先后执行两次抽1，共推进4格休息，最后只正常滑动一次。此时可分别付2钱处理两份机灵；全部选择移动则最终16钱币。"},
		{ID: "marine-cards-4-free", Action: "cards", Set: "marine", Mode: "snap", SuggestedSlots: []int{5}, Title: "卡牌4 II：捕捉也有免费机灵", Description: "卡牌4 II强度3，0钱币、声望0，第6槽538。", Goal: "捕捉538后正常滑动卡牌行动，再免费把赞助商移至1；不需要2钱，也不执行赞助商行动。"},
		{ID: "marine-university", Action: "association", Set: "marine", Title: "海洋大学：赞助商图标也能成为搜牌终点", Description: "20钱币，已有208科研图书馆和236灵长类学家，没有大学；协会I强度4，1名协会事务员。牌库顶550、201、247、458。", Goal: "取得灵长类大学，新增科研和灵长图标分别触发2与3钱币。搜牌翻到首张带灵长图标的247赞助商便入手；550和201依序放堆底，冲浪不执行。最后25钱币。"},
		{ID: "marine-university-skip", Action: "association", Set: "marine", Title: "海洋大学：可放弃搜牌并保留永久图标", Description: "20钱币，没有大学，协会I强度4，1名协会事务员；牌库顶为550、201。", Goal: "取得海洋动物大学后选择不搜牌。仍保留1科研和1海洋图标，占用大学槽和本轮通用指示牌；钱与牌库不变，休息时不重复获得搜牌。"},
		{ID: "pilfer-two", Action: "animals", Set: "base", Title: "偷窃2：第二次付款取决于剩余资源", Description: "20钱币、亚洲合作动物园，手持458日本猕猴，邻水3格饲养区；对手20魅力、1保护点数、7钱币、1张201手牌。", Goal: "付15钱币安置猕猴。先结算偷窃，切到对手视角支付5钱币；保护点数排名再次指向他，此时只余2钱，必须随机交出唯一手牌201。最终你有10钱币、7魅力和201；对手保留2钱币。"},
		{ID: "pilfer-tie", Action: "animals", Set: "base", Title: "偷窃：并列最高可以选择自己", Description: "双方均12魅力、0保护点数；你有20钱币、亚洲合作动物园和458，邻水3格空饲养区。", Goal: "先结算偷窃、后结算印刷7魅力。并列最高时选择自己，本次不转移资源，也不改偷第二名；保护点数均0时第二次偷窃不执行。最终5钱币、19魅力。"},
		{ID: "peaceful-venom", Action: "animals", Title: "和平模式：蓝框创造力与珊瑚分别结算", Set: "marine", Description: "20钱币、0枚X、双科研大学，手持538狮子鱼，小水族馆空置；动物I强度2。", Goal: "付16钱币入园。蓝框创造力代替毒液给1枚X，自身珊瑚创造力另给1枚X；印刷6魅力照常，最终4钱币、2枚X、6魅力。"},
		{ID: "peaceful-pilfer", Action: "animals", Title: "和平模式：偷窃2替换为疾跑2", Set: "base", Description: "20钱币、亚洲合作动物园，手持458日本猕猴，邻水3格饲养区空置；牌库顶201、417，动物I强度2。", Goal: "亚洲合作动物园提供前置图标并减费3，支付15钱币；蓝框疾跑从牌库抽201和417，获得印刷7魅力，不选择对手。"},
		{ID: "peaceful-constriction", Action: "animals", Title: "和平模式：缠绕替代机灵仍等滑动", Set: "base", Description: "20钱币、双科研大学，手持483红尾蚺，2格空饲养区；动物I强度2。", Goal: "支付16钱币、获得7魅力。动物卡滑至1后，才执行蓝框机灵；把赞助商移至1，不给其他玩家放缠绕标记。"},
		{ID: "peaceful-hypnosis", Action: "animals", Title: "和平模式：催眠替代果断追加自己的行动", Set: "base", Description: "20钱币、欧洲合作动物园，手持485极北蝰，1格空饲养区；动物I强度2、赞助商I强度5。", Goal: "付7钱币、获得2魅力，动物卡滑至1后再用蓝框果断执行赞助商收入。使用自己的强度5赞助商卡，获得5钱币并推进5格休息，最终18钱币。"},
		{ID: "sponsor-expedition-remove", Action: "sponsors", Title: "海洋科研远征：人物离园保留既有收益", Set: "marine", Description: "已有216天才沟通者，4名可用协会事务员、6魅力、20钱币；手持270，赞助商II强度5。", Goal: "270自身的海洋图标触发一次远征。选择弃园内216获得1保护点数，其未来效果停止，但既有4名协会事务员、6魅力和钱币不退还。"},
		{ID: "sponsor-expedition-dive", Action: "sponsors", Title: "海洋科研远征：无需弃人物也能蛙潜", Set: "marine", Description: "20钱币，手持270，园内没有人物；牌库顶为550、223、201，赞助商II强度5。", Goal: "270自身海洋图标触发后，直接蛙潜3，公开三张并选择223入手，其余弃置；550的冲浪不触发，不花钱、不另得保护点数。"},
		{ID: "bga-tunnel-later", Action: "sponsors", Title: "BGA后建隧道：已有空水族馆也不迁移", Set: "marine", Description: "20钱币，已有小水族馆但完全空置，手持279；赞助商II强度5。", Goal: "按BGA当前执行规则，大小水族馆和隧道按同一家族计算首次。建隧道得2魅力，本次不会开启迁移窗口；旧馆是否空置不影响限制。", SuggestedCells: []Hex{{0, 0}, {0, 1}}},
		{ID: "sponsor-small-program", Action: "animals", Title: "小动物计划：加打在先，公共取牌在后", Set: "base", Description: "已有228小动物计划，30钱币；手持405耳廓狐和419欧洲獾，有1格与2格空饲养区，动物I强度2，声望0。", Goal: "先付8钱打耳廓狐，再选择付5钱追加欧洲獾；随后取第6槽的404狞猫。最后才滑动行动并执行机灵和推动。最终17钱币、6魅力；不能把刚取的展示区卡牌倒用作追加动物。"},
		{ID: "sponsor-researcher-cover", Action: "build", Title: "多样性研究者：覆盖水域仍须连接", Set: "base", Description: "已有219多样性研究者，20钱币；地图0左上两格水域仍空，建造I强度1。", Goal: "在左上边界水格0,0建1格饲养区，正常支付2钱；之后该格不再提供水域邻接。研究者不免除费用、重叠、连接或地图II门槛。", SuggestedCells: []Hex{{0, 0}}},
		{ID: "sponsor-researcher-animal", Action: "animals", Title: "多样性研究者：免岩石，不免费用", Set: "base", Description: "已有219，手持486泽西虎蛇，20钱币；1格空饲养区不邻岩，动物I强度2。", Goal: "正常付4钱币并入住1格饲养区，忽略岩石邻接，获得印刷2魅力。原卡的1枚岩石图标仍然保留。"},
		{ID: "sponsor-tunnel", Action: "sponsors", Title: "海底隧道：水格仍是水，建筑不加图标", Set: "marine", Description: "20钱币，手持279海底隧道；已有左侧1格标准饲养区，赞助商II强度5，建造I。", Goal: "免费将隧道放在相邻两水格0,0和0,1，取得2魅力。它有2点水族馆容量，但不提供水图标；本局面没有可迁动物，跳过迁移。", SuggestedCells: []Hex{{0, 0}, {0, 1}}},
		{ID: "animal-camouflage", Action: "animals", Title: "伪装：只免一次条件，不免费用", Set: "marine", Description: "30钱币，手持548直立海马和549真蛸；有邻水邻岩的空大水族馆，动物I强度5，没有科研图标。", Goal: "先安置548并取得伪装，育儿袋可跳过保留549。第二只549用548的机会忽略1科研条件，仍付9钱币和占2容量；不能先用尚未获得的伪装。"},
		{ID: "animal-symbiosis", Action: "animals", Title: "共生：只复制另一海洋动物一项能力", Set: "marine", Description: "已有552绿海龟住满小水族馆，6魅力、30钱币；手持535鲨鼻虾虎鱼，大水族馆空置，动物I强度2。", Goal: "付7钱币安置535，选择复制552的蛙潜。园内2海洋加1爬行，共翻3张，从201和223中选1张赞助商；不重复552的印刷6魅力。"},
		{ID: "animal-scavenging", Action: "animals", Title: "食腐：只能从随机抽出的弃牌中选", Set: "base", Description: "20钱币，手持490古尔德巨蜥，3格空饲养区；弃牌堆只有201和417，动物I强度2。", Goal: "付15钱币入园；食腐随机查看这2张弃牌并保留1张，不限动物。未选牌回弃牌堆，牌库不减少；最后获得印刷6魅力。"},
		{ID: "animal-glide", Action: "animals", Title: "滑翔：双海洋图标给两次奖励", Set: "marine", Description: "20钱币、3声望，手持550罗盘水母、545后鳍锯鳐和201；大小水族馆均为空，动物I强度2。", Goal: "付10钱币安置水母，滑翔弃545和201：双海洋图标提供2次独立奖励，201不提供奖励。两次都选2魅力，最终10钱币、10魅力。"},
		{ID: "animal-scuba-marketing", Action: "animals", Title: "蛙潜接营销：先找到，再付钱打出", Set: "marine", Description: "30钱币，手持551赤蠵龟，大小水族馆均为空；牌库顶为550、223，动物I强度2。", Goal: "付23钱币，用大水族馆3容量安置龟。先蛙潜：海洋和爬行图标各计1，公开2张取223；再营销付3钱打223。最终4钱币、8魅力。"},
		{ID: "animal-monkey-gang", Action: "animals", Title: "猴子帮：赞助商上的灵长图标也符合", Set: "marine", Description: "20钱币，手持559克氏冕狐猴，3格空饲养区；牌库顶依次550、201、236。动物I强度2。", Goal: "付17钱币入园；猴子帮遇到首张带灵长图标的236赞助商便取入手牌，前两张保持顺序放牌库底，不触发冲浪。加上跳跃2，最终5钱币、7魅力、休息记录条2。"},
		{ID: "geographical-last", Action: "animals", Title: "地理动物园：最后一个洲区标记", Set: "base", Description: "地图9，其他四洲标记已移除；非洲区有1格空饲养区，手持405耳廓狐，20钱币，动物I强度2。", Goal: "安置耳廓狐后选择非洲奖励2魅力。最后标记额外给1保护点数，加上动物印刷3魅力，最终5魅力、1保护点数、12钱币；机灵等行动滑动后执行。"},
		{ID: "rescue-station", Action: "build", Title: "救助站：保留图标，忽略自身效果", Set: "base", Description: "地图10，已有239食肉动物专家，手持407苏门答腊虎，20钱币；建造I强度1。", Goal: "覆盖救护刨挖格，弃手牌407抽201，再将407救护。无需支付动物费用或满足其条件；食肉图标仍让239给3钱币。最终21钱币，虎自身分数与能力不执行。", SuggestedCells: []Hex{{0, 0}}},
		{ID: "sponsor-engineer", Action: "build", Title: "工程师：付费复制本次建筑", Set: "base", Description: "已有217工程师，20钱币，建造I强度2。先在左边界放1格标准饲养区。", Goal: "正常建造后，可额外复制同款1格饲养区，仍付2钱，不再占强度。两栋合计4钱；复制完成或跳过后，建造卡才滑到1。", SuggestedCells: []Hex{{0, 2}}, SuggestedExtraCells: []Hex{{0, 3}}},
		{ID: "sponsor-gardener", Action: "sponsors", Title: "景观设计师：免费休憩亭也触发X", Set: "marine", Description: "20钱币，手持276景观设计师，赞助商II强度5。地图上没有休憩亭。", Goal: "先放本牌免费休憩亭：休憩亭自身给1魅力，并触发1枚X；之后按当前休憩亭数再得1魅力。同一行动再放休憩亭，也不再给X。", SuggestedCells: []Hex{{0, 2}}},
		{ID: "sponsor-expansion", Action: "sponsors", Title: "澳大利亚会议：原地扩大一格", Set: "marine", Description: "已有405耳廓狐住在左边界1格饲养区，魅力3、20钱币，手持269，赞助商II强度5。", Goal: "本牌澳洲图标触发免费扩建。保留饲养区全部旧格，只新增相邻1格；领取新格2声望，已有动物再得2魅力。动物和饲养区编号不变。", SuggestedCells: []Hex{{0, 4}}},
		{ID: "sponsor-archeologist", Action: "build", Title: "考古学家：复制未覆盖奖励", Set: "base", Description: "已有221，左边界有1格饲养区；20钱币，建造I强度1。相邻边界格印有2声望。", Goal: "建造覆盖边界2声望格，额外选择地图上仍未覆盖的10钱奖励。最终28钱、2声望；被复制的10钱格仍未覆盖，可供以后再选。", SuggestedCells: []Hex{{0, 4}}},
		{ID: "sponsor-excavation", Action: "sponsors", Title: "发掘场：每个奖励连续领取两次", Set: "marine", Description: "手持271发掘场，20钱币；赞助商II强度5，建造II已升级。预设建筑覆盖1个取牌奖励。", Goal: "免费放置原版5格独有建筑，覆盖的取牌奖励连续领取两次。每次均可从牌库或当前声望范围选牌；中途不能切换其他覆盖奖励。", SuggestedCells: []Hex{{0, 2}, {0, 3}, {1, 1}, {2, 1}, {3, 0}}},
		{ID: "sponsor-okapi", Action: "sponsors", Title: "霍加狓厩舍：自身图标与有限标记", Set: "base", Description: "已有208科研图书馆，20钱币；手持253与223，赞助商II强度5。", Goal: "放置253建筑，入场3枚标记先就位；自身食草图标可花1枚并付3钱打223。两枚科研分别给2钱，标记剩2枚；不额外滑动行动卡。", SuggestedCells: []Hex{{0, 2}, {1, 2}, {2, 1}, {3, 1}}},
		{ID: "sponsor-breeding", Action: "association", Title: "繁育赞助商：两张牌各替代一个图标", Set: "base", Description: "已有猎豹的2枚食肉图标，215和218各有2枚标记；20钱币，协会I强度5。", Goal: "选择食肉项目中档，勾选215、218各花1枚，达到4图标。图标替代不成为园内图标；领取4保护点数和所选地图奖励。"},
		{ID: "sponsor-waza-base", Action: "sponsors", Title: "WAZA专项任务：基础版检索", Set: "base", Description: "声望6，手持227。牌库顶依次为201、417、405；赞助商II强度5。", Goal: "选择小型，首张匹配动物405入手；201与417进入弃牌堆。选择保持到牌离园，之后小型动物吸引+2，禁止大型，3格动物不受影响。"},
		{ID: "sponsor-waza-marine", Action: "sponsors", Title: "WAZA专项任务：海洋版检索", Set: "marine", Description: "声望6，手持新版227。牌库顶依次为201、417、405；赞助商II强度5。", Goal: "选择小型，405入手；未命中的201与417依序放回牌库底，不进入弃牌堆，也不触发冲浪。大小分类按牌面要求，和实际住房无关。"},
		{ID: "sponsor-donation", Action: "sponsors", Title: "科研发表：本牌图标立即减免捐款", Set: "marine", Description: "已有201的1枚科研，20钱币，手持273科研发表；协会未升级，赞助商II强度5。", Goal: "273打出后共2枚科研；其即时捐赠无需协会II，首个2钱捐款格被减至0钱。获得1保护点数，仍占用正常捐款格；下次捐款为5减2等于3钱。"},
		{ID: "bonus-university", Action: "sponsors", Title: "保护点数5：公共大学奖励与图标触发", Set: "base", Description: "保护点数4、20钱币，已有208和223；手持205。保护点数5旁有免费大学和10钱。", Goal: "打205获得1保护点数，到5时选择大学，再拿双科研大学；两枚科研分别触发208。公共大学片拿走不补，外层205的收益随后继续。"},
		{ID: "bonus-marketing", Action: "sponsors", Title: "保护点数奖励：按牌等级付钱打赞助商", Set: "base", Description: "保护点数4、20钱币，已有208和双科研大学，手持205与223；5旁放置付钱赞助商奖励。", Goal: "打205达到保护点数5，领取奖励后支付3钱打出223；它的两枚科研触发208。此时不消耗外层赞助商等级，也不另滑动行动卡。"},
		{ID: "bonus-multiplier", Action: "sponsors", Mode: "money", Title: "双重：两枚标记连续执行三次", Set: "base", Description: "赞助商I位于强度2，附有两枚双重，起始20钱币。", Goal: "连续三次选择赞助商收入，各获得2钱；完成整组后仅滑动一次行动卡。本题结束为26钱币、休息记录条6。"},
		{ID: "sponsor-chain", Action: "sponsors", Title: "赞助商II：科研图标接力", Set: "base", Description: "已有208科研图书馆，20钱币；手持223科研学院和205大猩猩野外研究，赞助商II强度5。", Goal: "先打等级3的223，逐枚科研使208给钱2；再用新科研满足205条件。两牌等级合计6，不花6钱币；最后共26钱币、1保护点数、2声望。"},
		{ID: "sponsor-self", Action: "sponsors", Title: "科学博物馆：自触发与当前计数", Set: "base", Description: "已有223、201、209，共4科研；20钱币，手持204科学博物馆，赞助商II强度5。", Goal: "204入场后共有5科研：黄色即时奖给10钱币，蓝色持续效果仅被新增的本牌科研触发1次，得到1保护点数。旧4枚不补触发。"},
		{ID: "sponsor-building", Action: "sponsors", Title: "独有建筑：两枚水图标触发两次", Set: "base", Description: "声望3，手持245水族馆；建造II已升级，赞助商II强度5。", Goal: "必须放置245的独有建筑才能打牌。两枚印刷水图标分别触发魅力2；独有建筑本身不能住动物，也不额外再加水图标。", SuggestedCells: []Hex{{0, 4}, {1, 3}, {2, 3}, {2, 4}}},
		{ID: "sponsor-opponent", Title: "跨玩家：专家立即获得收入", Set: "base", Description: "你有猎豹401、5格空饲养区与60钱币，动物I强度2；对手已有239食肉动物专家，10钱币。", Goal: "猎豹带两枚食肉图标，对手立即得到两次3钱币。本人的魅力与疾跑仍照常选择顺序结算；不会等对手回合才发钱。"},
		{ID: "shark-reef", Title: "鲨鱼袭击：只算印刷分，回合末补列", Set: "marine", Description: "手持544加勒比真鲨，声望0，第一张展示区卡牌是印刷3魅力的耳廓狐，大小水族馆均为空。", Goal: "支付20钱币并用3容量安置544。狩猎耳廓狐得1魅力，不执行机灵；空位保留到全部奖励结算完毕。另领本牌5魅力、1声望。"},
		{ID: "mark-reef", Title: "标记：行动滑动后再选目标", Set: "marine", Description: "手持529公主海葵，动物I强度2，已有大小水族馆，声望0。第6张展示区卡牌是狼。", Goal: "安置海葵并领取3魅力，行动卡滑到1后再标记第6张狼。标记不受声望范围限制，牌仍留在展示区。"},
		{ID: "mark-digging", Title: "标记：刨挖弃牌改为收入手牌", Set: "marine", Description: "展示区第6张狼已被你标记，手持541蓝斑条尾魟，动物I强度2。", Goal: "打出541，用刨挖弃掉被你标记的狼。狼应转入你的手牌，不进弃牌堆、不额外得2钱币；随后立即补列。"},
		{ID: "mark-taken", Action: "cards", Mode: "snap", SuggestedSlots: []int{5}, Title: "标记：自己捕捉也得2钱币", Set: "base", Description: "地图12，展示区第6张狼已被你标记，卡牌I位于强度5，声望0。", Goal: "执行捕捉，取回自己标记的狼。牌进入手牌，标记返回，并获得2钱币。捕捉和标记均不检查声望范围。"},
		{ID: "reef-trade", Title: "珊瑚交换：一枚X换5钱币", Set: "marine", Description: "手持531拟刺尾鲷，已有大小水族馆、1枚X，动物I强度2。", Goal: "先支付9钱币安置531，再决定珊瑚交换。一次触发只能选一个方向，也可以跳过；印刷4魅力只领取一次。"},
		{ID: "drawing-sawing", Action: "association", Title: "设计图：锯除中央空饲养区", Set: "base", Description: "地图13，保留中央初始2格空饲养区，另有猎豹和5格饲养区，协会I强度5。", Goal: "支持食肉动物项目后揭开锯除方块，移除中央空饲养区获得4钱币。空标准饲养区可选，已住动物的饲养区不可选。"},
		{ID: "ai-mask", Action: "build", Title: "人工智能：强度改变与行动锁定", Set: "base", Description: "地图12，建造II位于槽1，初始强度1。左下角有一枚AI标记。", Goal: "在左下角盖1格饲养区。观察基础强度变为2，但本次行动仍只有开始时的1点预算。", SuggestedCells: []Hex{{0, 5}}},
		{ID: "caves-store", Action: "build", Title: "洞穴：储藏手牌与收入", Set: "base", Description: "地图11，已有边界1格饲养区，手持猎豹和狼。相邻格可领取储藏奖励。", Goal: "建造相邻1格饲养区后储藏1张手牌。存入时不收钱；每次休息每张收入2。完成后可随时取回。", SuggestedCells: []Hex{{1, 4}}},
		{ID: "tournament-boost", Title: "T1：弃牌增强只限每回合一次", Set: "base", Description: "T1的弃牌增强已解锁；动物I处于强度1，手持猎豹和狼，有4格空饲养区。", Goal: "弃掉猎豹使动物行动强度达到2，然后安置狼。增强不消耗X，也不重复结算弃掉卡的效果。"},
		{ID: "sprint-chain", Title: "猎豹 → 狼：同次行动继续出牌", Set: "base", Description: "预设局面：60 钱币、5 格与 4 格空饲养区，动物 I 位于强度 5。猎豹的疾跑会抽到狼。", Goal: "先打猎豹，完成抽牌及印刷收益，再打刚抽到的狼。观察群居计入猎豹的两枚食肉图标。"},
		{ID: "clever-timing", Title: "机灵：先滑动，再调整", Set: "base", Description: "预设局面：动物 I 强度 5，手持耳廓狐与狼，拥有空饲养区。", Goal: "耳廓狐的机灵须等第二张动物打完，或你主动结束出牌后，再移动行动卡。"},
		{ID: "reef-sequence", Title: "珊瑚礁：旧效果也会触发", Set: "marine", Description: "预设局面：已有 530 太平洋双锯鱼和大小水族馆，手持 536 长角箱鲀，动物 I 强度 2。", Goal: "用 1 点大水族馆容量安置 536。先结算原有 530 的珊瑚魅力，最后执行赞助商推动。"},
		{ID: "project-rewards", Action: "association", Title: "支持保护点数：决定两组奖励的先后", Set: "base", Description: "预设局面：已有猎豹，提供两枚食肉图标；协会 I 强度 5，1 名可用协会事务员。", Goal: "支持 110 食肉动物项目的右档。先领取地图方块收入 5，再取 2 保护点数，并处理保护点数 2 的升级或协会事务员奖励。"},
	}
}

// Exercises are fixed, limited positions using real cards and the production
// reducer. They are not a filtered substitute deck or a bypass for full games.
func NewExercise(id string, seed uint64) (*State, error) {
	return NewExerciseForReplay(id, seed, InitialReputation)
}

// Explicit exercise overrides still apply after the recorded setup epoch.
func NewExerciseForReplay(id string, seed uint64, initialReputation int) (*State, error) {
	var info *ExerciseInfo
	for _, x := range Exercises() {
		if x.ID == id {
			copy := x
			info = &copy
			break
		}
	}
	if info == nil {
		return nil, fmt.Errorf("未知结算练习")
	}
	s, err := newRulesetWithInitialReputation([]string{"你的动物园", "对手（预设）"}, seed, info.Set, false, initialReputation, nil)
	if err != nil {
		return nil, err
	}
	s.Exercise = id
	s.Phase = "playing"
	s.Pending = []Choice{}
	s.Messages = []string{}
	s.Active = 0
	s.Turn = 0
	s.Deck = append(s.Deck, s.Players[0].Hand...)
	p := &s.Players[0]
	p.MapID = "0"
	p.Money = 60
	p.Hand = []string{}
	p.Played = []string{}
	p.Enclosures = []Enclosure{}
	p.Partners = []string{}
	p.Universities = []string{}
	p.Appeal = 0
	// Reserve each physical card once before assigning it to hand, draw order,
	// or an already-played position. Unreserved cards remain in the full deck.
	reserved := []string{}
	switch id {
	case "marine-sponsors-1-money":
		reserved = []string{"208"}
	case "marine-sponsors-1-range":
		reserved = []string{"201", "205", "223"}
	case "marine-sponsors-2-chain":
		reserved = []string{"201", "205", "208", "223"}
	case "marine-sponsors-2-zero":
		reserved = []string{"228"}
	case "marine-sponsors-2-nested":
		reserved = []string{"253", "223", "208"}
	}
	if id == "marine-animals-1-i" || id == "marine-animals-1-ii" {
		reserved = []string{"420", "419", "201"}
	}
	if id == "marine-animals-2-proof" {
		reserved = []string{"486", "201", "417", "223", "405", "550", "419", "247", "208"}
	}
	if id == "marine-animals-2-empty" {
		reserved = []string{"486", "201", "223", "247", "208", "209", "205"}
	}
	if id == "marine-animals-2-immediate" {
		reserved = []string{"420", "417", "223", "405", "550", "201"}
	}
	if id == "marine-animals-4-mark" {
		reserved = []string{"486", "201", "223", "247", "550", "417", "405"}
	}
	if id == "marine-animals-4-chain" {
		reserved = []string{"486", "419", "201", "223", "247", "405"}
	}
	if strings.HasPrefix(id, "marine-association-4-") {
		reserved = []string{"201", "538", "247", "550", "545", "223", "417", "405"}
	}
	if id == "constriction-place" {
		reserved = []string{"483"}
	}
	if strings.HasPrefix(id, "marine-cards-") {
		reserved = []string{"201", "223", "247", "550", "545", "538", "417", "405", "419"}
	}
	if id == "marine-university" {
		reserved = []string{"208", "236", "550", "201", "247", "458"}
	}
	if id == "marine-university-skip" {
		reserved = []string{"550", "201"}
	}
	if id == "pilfer-two" || id == "pilfer-tie" {
		reserved = []string{"458", "201"}
	}
	if id == "peaceful-venom" {
		reserved = []string{"538"}
	}
	if id == "peaceful-pilfer" {
		reserved = []string{"458", "201", "417"}
	}
	if id == "peaceful-constriction" {
		reserved = []string{"483"}
	}
	if id == "peaceful-hypnosis" {
		reserved = []string{"485"}
	}
	if id == "sponsor-expedition-remove" {
		reserved = []string{"270", "216"}
	}
	if id == "sponsor-expedition-dive" {
		reserved = []string{"270", "550", "223", "201"}
	}
	if id == "bga-tunnel-later" {
		reserved = []string{"279"}
	}
	if id == "sponsor-small-program" {
		reserved = []string{"228", "405", "419", "404"}
	}
	if id == "sponsor-researcher-cover" {
		reserved = []string{"219"}
	}
	if id == "sponsor-researcher-animal" {
		reserved = []string{"219", "486"}
	}
	if id == "sponsor-tunnel" {
		reserved = []string{"279"}
	}
	if id == "animal-camouflage" {
		reserved = []string{"548", "549"}
	}
	if id == "animal-symbiosis" {
		reserved = []string{"535", "552", "201", "417", "223"}
	}
	if id == "animal-scavenging" {
		reserved = []string{"490", "201", "417"}
	}
	if id == "animal-glide" {
		reserved = []string{"550", "545", "201"}
	}
	if id == "animal-scuba-marketing" {
		reserved = []string{"551", "550", "223"}
	}
	if id == "animal-monkey-gang" {
		reserved = []string{"559", "550", "201", "236"}
	}
	if id == "geographical-last" {
		reserved = []string{"405"}
	}
	if id == "rescue-station" {
		reserved = []string{"407", "239", "201"}
	}
	if id == "sponsor-engineer" {
		reserved = []string{"217"}
	}
	if id == "sponsor-gardener" {
		reserved = []string{"276"}
	}
	if id == "sponsor-expansion" {
		reserved = []string{"269", "405"}
	}
	if id == "sponsor-archeologist" {
		reserved = []string{"221"}
	}
	if id == "sponsor-excavation" {
		reserved = []string{"271", "201", "417"}
	}
	if id == "sponsor-okapi" {
		reserved = []string{"253", "223", "208"}
	}
	if id == "sponsor-breeding" {
		reserved = []string{"401", "215", "218"}
	}
	if id == "sponsor-waza-base" || id == "sponsor-waza-marine" {
		reserved = []string{"227", "201", "417", "405"}
	}
	if id == "sponsor-donation" {
		reserved = []string{"201", "273"}
	}
	if id == "bonus-university" || id == "bonus-marketing" {
		reserved = []string{"205", "208", "223"}
	}
	if id == "sprint-chain" || id == "clever-timing" {
		reserved = []string{"401", "417", "405", "407"}
	}
	if id == "caves-store" || id == "tournament-boost" {
		reserved = []string{"401", "417"}
	}
	if id == "project-rewards" || id == "drawing-sawing" {
		reserved = []string{"401"}
	}
	if id == "reef-sequence" {
		reserved = []string{"530", "536"}
	}
	if id == "mark-reef" {
		reserved = []string{"529", "417"}
	}
	if id == "mark-digging" {
		reserved = []string{"541", "417"}
	}
	if id == "mark-taken" {
		reserved = []string{"417"}
	}
	if id == "reef-trade" {
		reserved = []string{"531"}
	}
	if id == "shark-reef" {
		reserved = []string{"544", "405"}
	}
	if id == "sponsor-chain" {
		reserved = []string{"208", "223", "205"}
	}
	if id == "sponsor-self" {
		reserved = []string{"204", "223", "201", "209"}
	}
	if id == "sponsor-building" {
		reserved = []string{"245"}
	}
	if id == "sponsor-opponent" {
		reserved = []string{"401", "239"}
	}
	for _, card := range reserved {
		s.Deck = remove(s.Deck, card)
		s.Discard = remove(s.Discard, card)
		for i, v := range s.Display {
			if v == card {
				s.Display[i] = ""
			}
		}
		for i := range s.Players {
			s.Players[i].Hand = remove(s.Players[i].Hand, card)
		}
	}
	// Return replaced fixture hands to the draw pile, without changing hidden
	// cards in the other player's seat. Opening waves are intentionally ignored.
	if err = s.refillChecked(true); err != nil {
		return nil, err
	}
	order := []string{"build", "cards", "association", "sponsors", "animals"}
	if info.Set == "marine" {
		order = []string{"build", "animals", "cards", "association", "sponsors"}
	}
	if info.Action == "association" {
		order = []string{"animals", "build", "cards", "sponsors", "association"}
	}
	if info.Action == "build" {
		order = []string{"build", "cards", "animals", "sponsors", "association"}
	}
	if info.Action == "cards" {
		order = []string{"animals", "build", "sponsors", "association", "cards"}
	}
	if info.Action == "sponsors" {
		order = []string{"animals", "build", "cards", "association", "sponsors"}
	}
	if id == "sponsor-opponent" {
		order = []string{"build", "animals", "cards", "association", "sponsors"}
	}
	if id == "tournament-boost" {
		order = []string{"animals", "build", "cards", "sponsors", "association"}
	}
	p.Actions = []ActionCard{}
	for _, k := range order {
		p.Actions = append(p.Actions, ActionCard{Kind: k})
	}
	switch id {
	case "marine-sponsors-1-money", "marine-sponsors-1-range", "marine-sponsors-1-after", "marine-sponsors-1-repeat", "marine-sponsors-2-income", "marine-sponsors-2-repeat", "marine-sponsors-2-chain", "marine-sponsors-2-zero", "marine-sponsors-2-nested":
		p.Money, p.Reputation, p.X = 20, 0, 0
		power, variant, up := 5, 2, true
		replaceDisplay := func(ids []string) { s.Deck = append(s.Deck, s.Display...); s.Display = ids }
		if strings.HasPrefix(id, "marine-sponsors-1-") {
			variant = 1
		}
		switch id {
		case "marine-sponsors-1-money":
			power = 4
			p.Money, p.X = 0, 1
			replaceDisplay([]string{"208"})
		case "marine-sponsors-1-range":
			power = 2
			p.Reputation, p.X = 3, 1
			replaceDisplay([]string{"201", "205", "223"})
		case "marine-sponsors-1-after":
			up = false
			p.Money = 0
		case "marine-sponsors-1-repeat":
			power = 2
			p.Money = 10
			p.Multipliers = map[string]int{"sponsors": 1}
		case "marine-sponsors-2-income":
			up = false
		case "marine-sponsors-2-repeat":
			power = 2
			p.Multipliers = map[string]int{"sponsors": 1}
		case "marine-sponsors-2-chain":
			p.Money, p.Reputation = 0, 2
			p.Played = []string{"208"}
			p.Hand = []string{"223"}
			replaceDisplay([]string{"201", "205"})
		case "marine-sponsors-2-zero":
			up = false
			p.Reputation = 3
			p.Hand = []string{"228"}
		case "marine-sponsors-2-nested":
			p.Played = []string{"208"}
			p.Hand = []string{"253", "223"}
		}
		moveAction(p, "sponsors", power)
		p.Actions[power-1].Variant, p.Actions[power-1].Upgraded = variant, up
	case "marine-animals-1-i", "marine-animals-1-ii", "marine-animals-2-proof", "marine-animals-2-empty", "marine-animals-2-immediate", "marine-animals-4-mark", "marine-animals-4-chain":
		p.Money, p.Reputation, p.X = 20, 0, 0
		variant, power, up := 2, 2, false
		animals := []string{"486"}
		p.Hand = []string{"486"}
		if strings.HasPrefix(id, "marine-animals-1-") {
			variant, power = 1, 5
			if id == "marine-animals-1-ii" {
				power, up = 3, true
			}
			p.Hand = []string{"420", "419"}
			animals = p.Hand
			s.Deck = append([]string{"201"}, s.Deck...)
		}
		if id == "marine-animals-2-proof" {
			p.Hand = []string{"486", "201"}
			s.Deck = append([]string{"417", "223", "405", "550", "419", "247", "208"}, s.Deck...)
		}
		if id == "marine-animals-2-empty" {
			up = true
			s.Deck = append([]string{"201", "223", "247", "208", "209", "205"}, s.Deck...)
		}
		if id == "marine-animals-2-immediate" {
			p.Hand = []string{"420"}
			animals = p.Hand
			p.Partners = []string{"europe"}
			s.Deck = append([]string{"417", "223", "405", "550", "201"}, s.Deck...)
		}
		if strings.HasPrefix(id, "marine-animals-4-") {
			variant = 4
			s.Deck = append(s.Deck, s.Display...)
			s.Display = []string{"201", "223", "247", "550", "417", "405"}
			if id == "marine-animals-4-chain" {
				power, up = 3, true
				p.Hand = nil
				p.Reputation = 3
				animals = []string{"486", "419"}
				s.Display = []string{"201", "486", "419", "223", "247", "405"}
				s.DisplayMarks = map[string]int{"486": 0}
			}
		}
		moveAction(p, "animals", power)
		p.Actions[power-1].Variant = variant
		p.Actions[power-1].Upgraded = up
		for _, card := range animals {
			d, err := s.definition(card)
			if err != nil {
				return nil, err
			}
			if err := seedAnimalEnclosure(p, d.Animal); err != nil {
				return nil, err
			}
		}
	case "marine-build-1-first", "marine-build-1-last", "marine-build-2-distance", "marine-build-2-first":
		p.Money = 20
		p.Actions[0].Variant = 1
		p.Actions[0].Upgraded = id == "marine-build-1-last" || id == "marine-build-2-first"
		if strings.HasPrefix(id, "marine-build-2-") {
			p.Actions[0].Variant = 2
			p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}}, {ID: 2, Kind: "enclosure", Cells: []Hex{{1, 2}}}, {ID: 3, Kind: "enclosure", Cells: []Hex{{2, 1}}}}
		}
	case "marine-association-1-partner", "marine-association-1-university", "marine-association-1-animal", "marine-association-1-reserve":
		p.Money, p.X, p.Reputation = 20, 0, 0
		p.Actions[4].Variant = 1
		p.Actions[4].Upgraded = id != "marine-association-1-partner"
		if id == "marine-association-1-partner" {
			p.Partners = []string{"africa"}
		}
		if id == "marine-association-1-university" {
			p.Universities = []string{"science"}
		}
		if id == "marine-association-1-animal" {
			p.Universities = []string{"animal:primate"}
			s.Players[1].Universities = []string{"animal:sea_animal"}
			s.Players[1].Used["university:animal"] = 1
			s.Players[1].AssociationWorkers = map[string]int{"university": 1}
			s.Players[1].Available = 0
		}
		if id == "marine-association-1-reserve" {
			p.Partners = []string{"africa", "africa", "africa"}
			p.Conservation = 2
			p.Workers, p.Available = 2, 2
		}
	case "marine-association-4-determination", "marine-association-4-ordinary", "marine-association-4-card", "marine-association-4-repeat":
		p.Money, p.Reputation, p.X = 20, 0, 0
		p.Actions[4].Variant = 4
		s.Deck = append(s.Deck, s.Display...)
		s.Display = []string{"201", "538", "247", "550", "545", "223"}
		s.Deck = append([]string{"417", "405"}, s.Deck...)
		if id == "marine-association-4-determination" {
			p.Available = 0
			p.AssociationWorkers = map[string]int{"university": 1}
		}
		if id == "marine-association-4-card" || id == "marine-association-4-repeat" {
			p.Actions[4].Upgraded = true
			p.Workers, p.Available = 4, 4
		}
		if id == "marine-association-4-card" {
			p.Money = 0
			s.DisplayMarks = map[string]int{"538": 1}
		}
		if id == "marine-association-4-repeat" {
			p.Multipliers = map[string]int{"association": 1}
		}
	case "marine-build-3-size", "marine-build-3-duplicate", "marine-build-4-paid", "marine-build-4-reward":
		p.Money = 20
		p.Actions = []ActionCard{{Kind: "build", Variant: 3}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		if id == "marine-build-3-duplicate" || id == "marine-build-4-reward" {
			p.Actions[0].Upgraded = true
		}
		if id == "marine-build-4-paid" || id == "marine-build-4-reward" {
			p.Actions[0].Variant = 4
		}
	case "constriction-place":
		p.Money = 20
		p.Universities = []string{"science"}
		p.Hand = []string{"483"}
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		s.Players[1].Appeal = 5
		s.Players[1].Conservation = 1
		d, _ := s.definition("483")
		if err = seedAnimalEnclosure(p, d.Animal); err != nil {
			return nil, err
		}
	case "constriction-repeat", "constriction-x":
		p.Money = 20
		p.X = 2
		p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors", Constricted: true}}
		if id == "constriction-repeat" {
			p.Multipliers = map[string]int{"sponsors": 1}
		} else {
			moveAction(p, "sponsors", 1)
			p.X = 4
		}
	case "marine-cards-1", "marine-cards-3-low", "marine-cards-3-double", "marine-cards-4-paid", "marine-cards-4-repeat", "marine-cards-4-free":
		p.Money = 20
		p.Reputation = 0
		p.X = 0
		s.Deck = append(s.Deck, s.Display...)
		s.Display = []string{"201", "223", "247", "550", "545", "538"}
		s.Deck = append([]string{"417", "405", "419"}, s.Deck...)
		p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		variant, power, up := 4, 3, false
		switch id {
		case "marine-cards-1":
			variant, power = 1, 5
		case "marine-cards-3-low":
			variant = 3
		case "marine-cards-3-double":
			variant, power, up = 3, 5, true
		case "marine-cards-4-repeat":
			power = 2
			p.Multipliers = map[string]int{"cards": 1}
		case "marine-cards-4-free":
			up = true
			p.Money = 0
		}
		moveAction(p, "cards", power)
		p.Actions[power-1].Variant = variant
		p.Actions[power-1].Upgraded = up
	case "marine-university", "marine-university-skip":
		p.Money = 20
		p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		if id == "marine-university" {
			p.Played = []string{"208", "236"}
			s.Deck = append([]string{"550", "201", "247", "458"}, s.Deck...)
		} else {
			s.Deck = append([]string{"550", "201"}, s.Deck...)
		}
	case "pilfer-two", "pilfer-tie":
		p.Money = 20
		p.Partners = []string{"asia"}
		p.Hand = []string{"458"}
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		d, _ := s.definition("458")
		if err = seedAnimalEnclosure(p, d.Animal); err != nil {
			return nil, err
		}
		other := &s.Players[1]
		s.Deck = append(s.Deck, other.Hand...)
		other.Hand = []string{"201"}
		other.Money = 7
		other.Appeal = 20
		other.Conservation = 1
		if id == "pilfer-tie" {
			p.Appeal = 12
			other.Appeal = 12
			other.Conservation = 0
		}
	case "peaceful-venom", "peaceful-pilfer", "peaceful-constriction", "peaceful-hypnosis":
		s.Options.Peaceful = true
		p.Money = 20
		p.X = 0
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		cardID := map[string]string{"peaceful-venom": "538", "peaceful-pilfer": "458", "peaceful-constriction": "483", "peaceful-hypnosis": "485"}[id]
		p.Hand = []string{cardID}
		switch id {
		case "peaceful-venom", "peaceful-constriction":
			p.Universities = []string{"science"}
		case "peaceful-pilfer":
			p.Partners = []string{"asia"}
			s.Deck = append([]string{"201", "417"}, s.Deck...)
		case "peaceful-hypnosis":
			p.Partners = []string{"europe"}
		}
		if id == "peaceful-venom" {
			err = seedAquarium(p, "small_aquarium", 1, 0)
		} else {
			d, e := s.definition(cardID)
			if e != nil {
				return nil, e
			}
			err = seedAnimalEnclosure(p, d.Animal)
		}
		if err != nil {
			return nil, err
		}
	case "sponsor-expedition-remove", "sponsor-expedition-dive":
		p.Money = 20
		p.Hand = []string{"270"}
		p.Actions[4].Upgraded = true
		if id == "sponsor-expedition-remove" {
			p.Played = []string{"216"}
			p.Workers = 4
			p.Available = 4
			p.Appeal = 6
		} else {
			s.Deck = append([]string{"550", "223", "201"}, s.Deck...)
		}
	case "bga-tunnel-later":
		p.Money = 20
		p.Hand = []string{"279"}
		p.Actions[4].Upgraded = true
		p.Enclosures = []Enclosure{{ID: 1, Kind: "small_aquarium", Cells: []Hex{{0, 2}, {1, 1}}, Spaces: map[string]int{}}}
	case "sponsor-small-program":
		p.Played = []string{"228"}
		p.Hand = []string{"405", "419"}
		p.Money = 30
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		if err = seedEnclosures(p, []int{1, 2}); err != nil {
			return nil, err
		}
		s.Deck = append(s.Deck, s.Display[5])
		s.Display[5] = "404"
	case "sponsor-researcher-cover":
		p.Played = []string{"219"}
		p.Money = 20
	case "sponsor-researcher-animal":
		p.Played = []string{"219"}
		p.Hand = []string{"486"}
		p.Money = 20
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}}
	case "sponsor-tunnel":
		p.Hand = []string{"279"}
		p.Money = 20
		p.Actions[4].Upgraded = true
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}}
	case "animal-camouflage":
		p.Money = 30
		p.Hand = []string{"548", "549"}
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}, {Kind: "animals"}}
		if err = seedAquarium(p, "large_aquarium", 1, 1); err != nil {
			return nil, err
		}
	case "animal-symbiosis":
		p.Money = 30
		p.Appeal = 6
		p.Hand = []string{"535"}
		p.Played = []string{"552"}
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		if err = seedEnclosures(p, []int{2, 5}); err != nil {
			return nil, err
		}
		p.Enclosures[0].Kind = "small_aquarium"
		p.Enclosures[0].Spaces = map[string]int{"552": 2}
		p.Enclosures[1].Kind = "large_aquarium"
		p.Enclosures[1].Spaces = map[string]int{}
		s.Deck = append([]string{"201", "417", "223"}, s.Deck...)
	case "animal-scavenging", "animal-glide", "animal-scuba-marketing", "animal-monkey-gang":
		p.Money = 20
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
		if id == "animal-scavenging" || id == "animal-monkey-gang" {
			if err = seedEnclosures(p, []int{3}); err != nil {
				return nil, err
			}
			if id == "animal-scavenging" {
				p.Hand = []string{"490"}
				s.Discard = append(s.Discard, "201", "417")
			} else {
				p.Hand = []string{"559"}
				p.Enclosures = nil
				d, _ := s.definition("559")
				if err = seedAnimalEnclosure(p, d.Animal); err != nil {
					return nil, err
				}
				s.Deck = append([]string{"550", "201", "236"}, s.Deck...)
			}
		} else {
			if err = seedEnclosures(p, []int{2, 5}); err != nil {
				return nil, err
			}
			p.Enclosures[0].Kind = "small_aquarium"
			p.Enclosures[0].Spaces = map[string]int{}
			p.Enclosures[1].Kind = "large_aquarium"
			p.Enclosures[1].Spaces = map[string]int{}
			if id == "animal-glide" {
				p.Reputation = 3
				p.Hand = []string{"550", "545", "201"}
			} else {
				p.Money = 30
				p.Hand = []string{"551"}
				s.Deck = append([]string{"550", "223"}, s.Deck...)
			}
		}
	case "geographical-last":
		p.MapID = "9"
		p.Money = 20
		p.Hand = []string{"405"}
		p.ClaimedContinents = []string{"americas", "europe", "asia", "australia"}
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{2, 4}}}}
		p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
	case "rescue-station":
		p.MapID = "10"
		p.Money = 20
		p.Hand = []string{"407"}
		p.Played = []string{"239"}
		s.Deck = append([]string{"201"}, s.Deck...)
	case "sponsor-engineer":
		p.Money = 20
		p.Played = []string{"217"}
		p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
	case "sponsor-gardener", "sponsor-expansion", "sponsor-excavation":
		p.Money = 20
		p.Actions[4].Upgraded = true
		p.Hand = []string{map[string]string{"sponsor-gardener": "276", "sponsor-expansion": "269", "sponsor-excavation": "271"}[id]}
		if id == "sponsor-expansion" {
			p.Played = []string{"405"}
			p.Appeal = 3
			p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}, Animal: "405"}}
		}
		if id == "sponsor-excavation" {
			p.Actions[1].Upgraded = true
			s.Deck = append([]string{"201", "417"}, s.Deck...)
		}
	case "sponsor-archeologist":
		p.Money = 20
		p.Played = []string{"221"}
		p.Universities = []string{"science"}
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}}}
	case "sponsor-waza-base", "sponsor-waza-marine":
		p.Reputation = 6
		p.Money = 20
		p.Hand = []string{"227"}
		p.Actions[4].Upgraded = true
		s.Deck = append([]string{"201", "417", "405"}, s.Deck...)
	case "sponsor-okapi":
		p.Money = 20
		p.Played = []string{"208"}
		p.Hand = []string{"253", "223"}
		p.Actions[4].Upgraded = true
		p.Actions[1].Upgraded = true
	case "sponsor-donation":
		p.Money = 20
		p.Played = []string{"201"}
		p.Hand = []string{"273"}
		p.Actions[4].Upgraded = true
	case "bonus-multiplier":
		p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "sponsors"}, {Kind: "cards"}, {Kind: "build"}, {Kind: "association"}}
		p.Multipliers = map[string]int{"sponsors": 2}
		p.Money = 20
	case "bonus-university", "bonus-marketing":
		p.Money = 20
		p.Conservation = 4
		p.Hand = []string{"205"}
		p.Played = []string{"208", "223"}
		s.BonusTiles = map[string][]string{"5": {"university_1", "money_10"}, "8": {"draw_cards_3", "reputation_2"}}
		if id == "bonus-marketing" {
			p.Hand = []string{"205", "223"}
			p.Played = []string{"208"}
			p.Universities = []string{"science"}
			s.BonusTiles["5"] = []string{"marketing", "money_10"}
		}
	case "sponsor-chain", "sponsor-self", "sponsor-building":
		p.Actions[4].Upgraded = true
		p.Money = 20
		if id == "sponsor-chain" {
			p.Hand = []string{"223", "205"}
			p.Played = []string{"208"}
		}
		if id == "sponsor-self" {
			p.Hand = []string{"204"}
			p.Played = []string{"223", "201", "209"}
		}
		if id == "sponsor-building" {
			p.Hand = []string{"245"}
			p.Reputation = 3
			p.Actions[1].Upgraded = true
		}
	case "sponsor-opponent":
		p.Hand = []string{"401"}
		s.Players[1].Played = []string{"239"}
		s.Players[1].Money = 10
		if err = seedEnclosures(p, []int{5}); err != nil {
			return nil, err
		}
	case "mark-reef", "mark-digging", "reef-trade", "mark-taken", "shark-reef":
		if id == "mark-taken" {
			p.MapID = "12"
		} else {
			if err = seedEnclosures(p, []int{2, 5}); err != nil {
				return nil, err
			}
			p.Enclosures[0].Kind = "small_aquarium"
			p.Enclosures[0].Spaces = map[string]int{}
			p.Enclosures[1].Kind = "large_aquarium"
			p.Enclosures[1].Spaces = map[string]int{}
			card := map[string]string{"mark-reef": "529", "mark-digging": "541", "reef-trade": "531", "shark-reef": "544"}[id]
			p.Hand = []string{card}
		}
		if id == "shark-reef" {
			s.Deck = append(s.Deck, s.Display[0])
			s.Display[0] = "405"
		} else if id == "reef-trade" {
			p.X = 1
		} else {
			s.Deck = append(s.Deck, s.Display[5])
			s.Display[5] = "417"
			if id != "mark-reef" {
				s.DisplayMarks = map[string]int{"417": 0}
			}
		}
	case "ai-mask":
		p.MapID = "12"
		p.Actions[0].Upgraded = true
	case "caves-store":
		p.MapID = "11"
		p.Hand = []string{"401", "417"}
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{1, 5}}}}
	case "tournament-boost":
		p.MapID = "T1"
		p.Hand = []string{"401", "417"}
		p.DiscardBoostUnlocked = true
		p.Bonuses = []string{"income_take_card_and_unlock_discard_boost"}
		if err = seedEnclosures(p, []int{4}); err != nil {
			return nil, err
		}
	case "project-rewards", "drawing-sawing", "sponsor-breeding":
		if id == "drawing-sawing" {
			if err = ApplyMap(p, "13"); err != nil {
				return nil, err
			}
		}
		p.Hand = []string{}
		p.Played = []string{"401"}
		if id == "sponsor-breeding" {
			p.Played = append(p.Played, "215", "218")
			p.CardTokens = map[string]int{"215": 2, "218": 2}
			p.Partners = []string{"africa", "asia"}
			p.Universities = []string{"science"}
		}
		p.Appeal = 6
		p.Money = 20
		if err = seedEnclosures(p, []int{5}); err != nil {
			return nil, err
		}
		p.Enclosures[len(p.Enclosures)-1].Animal = "401"
		s.Projects = []Project{}
		for i, projectID := range []string{"110", "101", "103"} {
			d, e := s.definition(projectID)
			if e != nil {
				return nil, e
			}
			q := Project{ID: projectID, Name: d.Name, Row: "base", Tag: d.Project.Condition.Tag, Occupied: []int{-1, -1, -1}}
			q.Occupied[i] = -2
			for _, slot := range d.Project.Slots {
				q.Thresholds = append(q.Thresholds, slot.Condition.Minimum)
				q.Rewards = append(q.Rewards, slot.Reward.Conservation)
			}
			s.Projects = append(s.Projects, q)
		}
	case "sprint-chain":
		p.Hand = []string{"401"}
		s.Deck = append([]string{"417", "405", "407"}, s.Deck...)
		if err = seedEnclosures(p, []int{5, 4}); err != nil {
			return nil, err
		}
	case "clever-timing":
		p.Hand = []string{"405", "417"}
		s.Deck = append([]string{"401", "407"}, s.Deck...)
		if err = seedEnclosures(p, []int{1, 4}); err != nil {
			return nil, err
		}
	case "reef-sequence":
		p.Hand = []string{"536"}
		p.Played = []string{"530"}
		p.Appeal = 5
		if err = seedEnclosures(p, []int{2, 5}); err != nil {
			return nil, err
		}
		p.Enclosures[0].Kind = "small_aquarium"
		p.Enclosures[0].Spaces = map[string]int{"530": 1}
		p.Enclosures[1].Kind = "large_aquarium"
		p.Enclosures[1].Spaces = map[string]int{}
	}
	s.log(info.Description)
	s.log(info.Goal)
	return s, nil
}
func seedEnclosures(p *Player, sizes []int) error {
	for _, size := range sizes {
		found := false
		for _, cell := range boardReadOnly(p) {
			for r := 0; r < 6 && !found; r++ {
				for _, flip := range []bool{false, true} {
					shape := Shapes()[size]
					if len(sizes) == 2 && sizes[0] == 2 && sizes[1] == 5 {
						if size == 5 {
							shape = BuildingShape("large_aquarium", 5)
						}
					}
					cells := Transform(shape, r, flip, cell.Hex)
					if ValidateBuild(p, cells, false) != nil {
						continue
					}
					// Both fixed aquarium positions need water, even though their animal
					// happens not to print a terrain requirement.
					if len(sizes) == 2 && sizes[0] == 2 && sizes[1] == 5 && terrainNeighborCount(p, cells, "water") == 0 {
						continue
					}
					p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: cells})
					found = true
					break
				}
			}
			if found {
				break
			}
		}
		if !found {
			return fmt.Errorf("预设局面没有合法 %d 格建筑位置", size)
		}
	}
	return nil
}

func seedAnimalEnclosure(p *Player, a AnimalFacts) error {
	for _, cell := range boardReadOnly(p) {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(Shapes()[a.Size], rot, flip, cell.Hex)
				if ValidateBuild(p, cells, false) == nil && terrainNeighborCount(p, cells, "water") >= a.Water && terrainNeighborCount(p, cells, "rock") >= a.Rock {
					p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: cells})
					return nil
				}
			}
		}
	}
	return fmt.Errorf("预设局面没有满足水岩邻接的%d格标准饲养区", a.Size)
}

func seedAquarium(p *Player, kind string, water, rock int) error {
	for _, cell := range boardReadOnly(p) {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(BuildingShape(kind, 0), rot, flip, cell.Hex)
				if ValidateBuild(p, cells, false) == nil && terrainNeighborCount(p, cells, "water") >= max(1, water) && terrainNeighborCount(p, cells, "rock") >= rock {
					p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: kind, Cells: cells, Spaces: map[string]int{}})
					return nil
				}
			}
		}
	}
	return fmt.Errorf("没有合法邻水岩的预设水族馆")
}
