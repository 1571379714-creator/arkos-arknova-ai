package p21a
import "arknova.training/internal/game"
// Guarded integration: original module depends on H and only the current
// engine observation model may be used for its speculative transitions.
func(p *PolicyP21AZeroH) Advice(st *game.State,who,limit int)(game.Advice,error){
 base,e:=game.StrategyPolicyAdvice(st,who,limit,p.H);if e!=nil{return base,e}
 base.Method="P21-A-guarded-H-dependent"
 base.Warnings=append(base.Warnings,"P21-A接入版依赖H；多人及非普通行动保留H；未证明性能或棋力提升。")
 if len(st.Players)!=2||!game.NT03Ordinary(st){return base,nil}
 m,e:=game.StrategyObservationModel(st,who);if e!=nil{return base,e}
 stats:=PlayerStats{};cmd,e:=p.ChooseAction(m,who,&stats);if e!=nil{return base,e};cmd.Player=who
 if _,e=game.Apply(m,cmd);e!=nil{return base,e}
 base.Recommendations=[]game.StrategyRecommendation{{Command:cmd,Label:"P21-A接入版选择",Reasons:[]string{"观察模型内的P21-A参数策略，依赖H候选；非胜率。"}}};return base,nil
}
