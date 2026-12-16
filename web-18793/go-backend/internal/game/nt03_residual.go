package game

import (
 "encoding/json"
 "fmt"
 "math"
 "os"
 "sort"
)

const NT03Schema="visible-state9-semantic31-v2"
type NT03Network struct {
 BasePolicyHash string `json:"base_policy_hash"`
 FeatureSchema string `json:"feature_schema_version"`
 ModelVersion string `json:"model_version"`
 ResidualScale float64 `json:"residual_scale"`
 Enabled bool `json:"enabled"`
 Weights map[string]json.RawMessage `json:"network_weights"`
 W1 [][]float64 `json:"-"`; B1 []float64 `json:"-"`
 W2 [][]float64 `json:"-"`; B2 []float64 `json:"-"`
 W3 [][]float64 `json:"-"`; B3 []float64 `json:"-"`
}
func NT03LoadNetwork(path,baseHash string)(*NT03Network,error){
 b,e:=os.ReadFile(path);if e!=nil{return nil,e};var m NT03Network;if e=json.Unmarshal(b,&m);e!=nil{return nil,e}
 if m.BasePolicyHash!=baseHash||m.FeatureSchema!=NT03Schema||m.ResidualScale!=2||m.ModelVersion==""{return nil,fmt.Errorf("network metadata mismatch")}
 for _,p:=range []struct{k string;v any}{{"0.weight",&m.W1},{"0.bias",&m.B1},{"2.weight",&m.W2},{"2.bias",&m.B2},{"4.weight",&m.W3},{"4.bias",&m.B3}} {if e=json.Unmarshal(m.Weights[p.k],p.v);e!=nil{return nil,fmt.Errorf("network field %s: %w",p.k,e)}}
 if len(m.W1)!=32||len(m.B1)!=32||len(m.W2)!=16||len(m.B2)!=16||len(m.W3)!=1||len(m.B3)!=1{return nil,fmt.Errorf("network dimension mismatch")}
 for _,spec:=range []struct{w [][]float64;n int}{{m.W1,40},{m.W2,32},{m.W3,16}}{for _,row:=range spec.w {if len(row)!=spec.n{return nil,fmt.Errorf("network row dimension")};for _,x:=range row {if math.IsNaN(x)||math.IsInf(x,0){return nil,fmt.Errorf("nonfinite network")}}}}
 for _,row:=range [][]float64{m.B1,m.B2,m.B3}{for _,x:=range row{if math.IsNaN(x)||math.IsInf(x,0){return nil,fmt.Errorf("nonfinite bias")}}}
 return &m,nil
}
func nt03Layer(x []float64,w [][]float64,b []float64,relu bool)[]float64{
 y:=make([]float64,len(w));for i,row:=range w{y[i]=b[i];for j,v:=range row{y[i]+=v*x[j]};if relu {y[i]=max(0,y[i])}};return y
}
func (m *NT03Network) Predict(x []float64)float64{
 return math.Tanh(nt03Layer(nt03Layer(nt03Layer(x,m.W1,m.B1,true),m.W2,m.B2,true),m.W3,m.B3,false)[0])
}
func NT03Ordinary(s *State)bool{return s!=nil&&s.Phase=="playing"&&s.ActionDraft==nil&&s.Resolution==nil&&len(s.Pending)==0&&!s.InBreak&&!s.AwaitingConfirmation}

// Command features describe only the declared intent and currently visible
// objects. No successor Apply, neutral draw, or future random outcome is read.
func nt03Features(m *State,v View,who int,c Command,state NT02Features)[]float64{
 x:=append([]float64{},state.Normalized[:]...);p:=&m.Players[who]
 // 5 interpretable action classes, never opaque command/card identifiers.
 for _,kind:=range []string{"animals","build","cards","sponsors","association"}{z:=0.;if c.Action==kind{z=1};x=append(x,z)}
 // Public task intent, including donation outside Tasks.
 for _,kind:=range []string{"partner","reputation","project","university","donation"}{z:=0.;for _,task:=range c.Tasks{if task.Kind==kind||(kind=="donation"&&task.Kind=="donate"){z++}};if kind=="donation"&&c.Donate{z++};x=append(x,z)}
 power,_:=action(p,c.Action);gainX:=0.;if c.Mode=="x"{gainX=1};x=append(x,float64(power)/5,float64(c.Boost)/5,gainX)
 known:=map[string]bool{};for _,id:=range p.Hand{known[id]=true};for _,id:=range v.Display{known[id]=true}
 ids:=append([]string{},c.Cards...);for _,slot:=range c.Slots{if slot>=0&&slot<len(v.Display)&&v.Display[slot]!=""{ids=append(ids,v.Display[slot])}}
 kinds:=[3]float64{};appeal,cp,rep,cost,ready,money:=0.,0.,0.,0.,0.,0.;seen:=map[string]bool{}
 for _,id:=range ids{if !known[id]||seen[id]{continue};seen[id]=true;d,e:=m.definition(id);if e!=nil{continue}
  switch d.Kind{
  case "animal":kinds[0]++;appeal+=float64(d.Animal.Appeal);cp+=float64(d.Animal.Conservation);rep+=float64(d.Animal.Reputation);cost+=float64(d.Animal.Cost);if m.animalConditions(p,d.Animal)==nil{ready++}
  case "sponsor":kinds[1]++;appeal+=float64(d.Sponsor.PrintedRewards.Appeal);cp+=float64(d.Sponsor.PrintedRewards.Conservation);rep+=float64(d.Sponsor.PrintedRewards.Reputation);money+=float64(d.Sponsor.PrintedRewards.Money)
  case "project":kinds[2]++
  }
 }
 x=append(x,kinds[0]/3,kinds[1]/3,kinds[2]/3,appeal/20,cp/10,rep/10,cost/50,ready/3,money/20)
 // Proposed public geometry: size, reward coverage, centroid, terrain and
 // existing-building adjacency. No hidden outcomes or speculative successor.
 cells:=[]Hex{};for _,b:=range c.Buildings{cells=append(cells,b.Cells...)}
 occupied:=map[Hex]bool{};for _,b:=range p.Enclosures{for _,cell:=range b.Cells{occupied[cell]=true}}
 bonus:=map[Hex]bool{};water:=map[Hex]bool{};rock:=map[Hex]bool{};edges:=0.;q,r:=0.,0.
 for _,cell:=range cells{q+=float64(cell.Q);r+=float64(cell.R);for _,board:=range v.Board{if board.Hex==cell&&board.Bonus!=""{bonus[cell]=true};if adjacent(cell,board.Hex){if board.Terrain=="water"{water[board.Hex]=true};if board.Terrain=="rock"{rock[board.Hex]=true};if occupied[board.Hex]{edges++}}}}
 if len(cells)>0{q/=float64(len(cells));r/=float64(len(cells))}
 x=append(x,float64(len(cells))/10,float64(len(bonus))/5,q/10,r/10,float64(len(water))/5,float64(len(rock))/5,edges/10)
 reward,readiness:=0.,0.;for _,task:=range c.Tasks{if task.Kind!="project"{continue};for _,project:=range m.Projects{if project.ID!=task.Target{continue};if task.Tier>=0&&task.Tier<len(project.Rewards){reward+=float64(project.Rewards[task.Tier])};readiness+=strategyProjectReadiness(m,p,project)}}
 x=append(x,reward/10,readiness/10)
 for i:=9;i<len(x);i++{x[i]=max(-2,min(2,x[i]))};return x
}
type NT03Candidate struct {
 B1Added bool `json:"b1Added,omitempty"`
 Command Command `json:"command"`
 BaseScore float64 `json:"baseScore"`
 Score float64 `json:"score"`
 Features []float64 `json:"features"`
 Residual float64 `json:"residual"`
}
type NT03Evaluation struct {
 Advice Advice `json:"advice"`
 BaseAdvice Advice `json:"baseAdvice"`
 Candidates []NT03Candidate `json:"candidates"`
 Scale float64 `json:"scale"`
 Ordinary bool `json:"ordinary"`
}
// Independent research wrapper. Existing rule/evaluation files are unchanged.
// Evaluate every original candidate before residual sorting and final truncation.
func NT03Evaluate(s *State,who,limit int,p StrategyPolicy,net *NT03Network)(NT03Evaluation,error){
 out:=NT03Evaluation{};if e:=p.Validate();e!=nil{return out,e}
 if !NT03Ordinary(s){a,e:=StrategyPolicyAdvice(s,who,limit,p);out.Advice=a;out.BaseAdvice=a;return out,e}
 out.Ordinary=true;m,v,e:=strategyModel(s,who);if e!=nil{return out,e};if DecisionPlayer(s)!=who{return out,fmt.Errorf("not decision owner")}
 f,e:=NT02VisibleFeatures(s,who);if e!=nil{return out,e}
 a:=Advice{Player:who,Turn:v.Turn,Method:"visible-learned-plan-v1",Recommendations:[]StrategyRecommendation{},Warnings:[]string{"估值只使用当前可见信息；未知抽牌按张数估计，估值不代表最终分数或胜率。"}}
 if p==BaselineStrategyPolicy(){a.Method="visible-heuristic-v1"}
 horizon:=newStrategyHorizon(m,v,who,p)
 for _,c:=range strategyCandidates(m,who){r,e:=horizon.evaluate(c);if e==nil{a.Recommendations=append(a.Recommendations,r)}}
 if len(a.Recommendations)==0{return out,fmt.Errorf("no legal heuristic candidates")}
 sort.SliceStable(a.Recommendations,func(i,j int)bool{return a.Recommendations[i].Score>a.Recommendations[j].Score})
 gap:=0.;if len(a.Recommendations)>1{gap=a.Recommendations[0].Score-a.Recommendations[1].Score};out.Scale=max(.05,gap)
 out.BaseAdvice=a;out.BaseAdvice.Recommendations=append([]StrategyRecommendation{},a.Recommendations...)
 for i,r:=range a.Recommendations{
  x:=nt03Features(m,v,who,r.Command,f);delta:=0.;if net!=nil&&net.Enabled{delta=net.ResidualScale*out.Scale*net.Predict(x)}
  out.Candidates=append(out.Candidates,NT03Candidate{Command:r.Command,BaseScore:r.Score,Score:r.Score+delta,Features:x,Residual:delta});a.Recommendations[i].Score+=delta
 }
 sort.SliceStable(a.Recommendations,func(i,j int)bool{return a.Recommendations[i].Score>a.Recommendations[j].Score})
 if limit<=0{limit=3};limit=min(12,limit)
 if len(a.Recommendations)>limit{a.Recommendations=a.Recommendations[:limit]};if len(out.BaseAdvice.Recommendations)>limit{out.BaseAdvice.Recommendations=out.BaseAdvice.Recommendations[:limit]}
 out.Advice=a;return out,nil
}
