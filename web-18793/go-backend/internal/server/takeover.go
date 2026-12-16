package server
import("errors";"net/http";"slices")
// Temporary delegation never replaces seat credentials, names or game state.
func(s *Server) takeover(w http.ResponseWriter,req *http.Request){
 var in struct{Name string `json:"name"`;Enabled bool `json:"enabled"`};if !read(w,req,&in){return}
 r,e:=s.get(req);if e!=nil{sendError(w,404,e);return};r.Lock();defer r.Unlock()
 if !host(r,requestToken(req))&&!localSelfplayRequest(req,true){sendError(w,403,errors.New("只有房主或本机管理员可以设置托管"));return}
 if !r.Started||r.State==nil||r.State.Phase=="ended"{sendError(w,409,errors.New("需要进行中的对局"));return}
 seat:=-1;for i,p:=range r.Seats{if p.Name==in.Name{if seat>=0{sendError(w,409,errors.New("玩家名重复"));return};seat=i}}
 if seat<0{sendError(w,404,errors.New("找不到该玩家"));return}
 old:=slices.Clone(r.BotSeats)
 if in.Enabled{if !slices.Contains(r.BotSeats,seat){r.BotSeats=append(r.BotSeats,seat);slices.Sort(r.BotSeats)}}else{r.BotSeats=slices.DeleteFunc(slices.Clone(r.BotSeats),func(i int)bool{return i==seat})}
 if e=s.save(r);e!=nil{r.BotSeats=old;sendError(w,500,e);return}
 r.botError="";s.scheduleBotLocked(r);notify(r)
 send(w,200,map[string]any{"room":r.Code,"name":in.Name,"seat":seat+1,"enabled":in.Enabled,"running":r.botRunning})
}
