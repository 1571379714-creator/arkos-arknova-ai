package game
import("encoding/json";"sort")
// Strategy priority only: no legality mask, reducer rule, score or policy weight changes.
// m is the ordinary strategyModel projection, never the engine's hidden state.
func strategyProtectSponsorFourBefore(m *State,who int,rows []StrategyRecommendation){
 r:=m.Resolution
 if r==nil||r.Action!="sponsors"||r.Variant!=4||r.Upgraded||r.SponsorMode=="money"||r.SponsorWindow!="before"||r.SponsorExtraUsed||r.Played!=0||r.Input==nil||r.Input.Kind!="marineSponsorFour"{return}
 key:=func(c Command)string{b,_:=json.Marshal(c);return string(b)}
 risky:=map[string]bool{};hasViable:=false;hasRisk:=false
 for _,row:=range rows{
  c:=row.Command;if c.Choice!="exchange"&&c.Choice!="skip"{continue};n,e:=Apply(m,c);if e!=nil{continue}
  n=strategySettleKnownGains(n,who)
  // Do not speculate through other reward choices or unknown draws.
  if n.Resolution==nil||n.Resolution.Action!="sponsors"||n.Resolution.Played!=0||len(n.Pending)==0||n.Pending[0].Kind!="sponsorNext"||DecisionPlayer(n)!=who{continue}
  viable:=false
  for _,follow:=range strategyCandidates(n,who){if follow.Kind!="choice"||len(follow.Cards)==0{continue};if _,err:=Apply(n,follow);err==nil{viable=true;break}}
  if viable{hasViable=true}else{risky[key(c)]=true;hasRisk=true}
 }
 if !hasViable||!hasRisk{return}
 // Preserve the complete candidate set and numerical estimates. A verified
 // mandatory continuation takes priority over an unsupported exchange prefix.
 sort.SliceStable(rows,func(i,j int)bool{return !risky[key(rows[i].Command)]&&risky[key(rows[j].Command)]})
 for i:=range rows{if risky[key(rows[i].Command)]{rows[i].Reasons=append(rows[i].Reasons,"该可选兑换尚无已验证的赞助主行动后续；优先保留可完成路径")}}
}
