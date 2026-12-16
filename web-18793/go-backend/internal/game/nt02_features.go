package game

// NT02Features is a read-only research interface. It never receives a seed as a feature.
// Eight feature classes, nine scalars (opponent public progress has two tracks).
type NT02Features struct {
 Raw [9]float64 `json:"raw"`
 Normalized [9]float64 `json:"normalized"`
}

func NT02VisibleFeatures(s *State, who int) (NT02Features,error) {
 m,v,e:=strategyModel(s,who); if e!=nil{return NT02Features{},e}
 p:=v.Players[who];opp:=v.Players[1-who]
 // Same current recurring-income summary used by the heuristic; this omits
 // conditional sponsor/region effects. It is not a guaranteed future payout.
 mp:=&m.Players[who]
 income:=appealIncome(mp.Appeal)+kioskIncome(mp)+mapIncome(mp)+mp.Income
 f:=NT02Features{Raw:[9]float64{float64(p.Appeal),float64(p.Conservation),float64(p.Money),float64(income),float64(p.X),float64(p.HandCount),float64(p.TurnsTaken),float64(opp.Appeal),float64(opp.Conservation)}}
 div:=[9]float64{100,40,100,50,10,20,100,100,40}
 for i,x:=range f.Raw {f.Normalized[i]=max(-2,min(2,x/div[i]))}
 return f,nil
}
