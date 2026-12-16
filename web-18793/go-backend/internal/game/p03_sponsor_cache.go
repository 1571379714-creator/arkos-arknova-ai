package game
import("bytes";"crypto/sha256";"encoding/binary";"fmt";"encoding/json";"reflect";"sync";"time")
const p03MaxEntries=256
const p03MaxEstimatedBytes=4<<20
var p03Enabled bool
var p03Store=struct{sync.Mutex;Items map[[32]byte]*p03Entry;Stats P03CacheMetrics}{Items:map[[32]byte]*p03Entry{}}
type P03CacheMetrics struct{Hits,Misses,ParseCalls,ValidationCalls,ValidationHits,DefensiveCopies,CopyNanoseconds,Bypasses,Entries,EstimatedRetainedBytes,RawInputBytes uint64}
type p03Entry struct{Version int;ID,Kind string;Raw []json.RawMessage;Effects []SponsorEffect;Mu sync.Mutex;Valid bool}
func P03Configure(enabled bool){p03Enabled=enabled;p03Store.Lock();defer p03Store.Unlock();p03Store.Items=map[[32]byte]*p03Entry{};p03Store.Stats=P03CacheMetrics{}}
func P03CacheStats()P03CacheMetrics{p03Store.Lock();defer p03Store.Unlock();s:=p03Store.Stats;s.Entries=uint64(len(p03Store.Items));return s}
func p03Identity(version int,d Definition)[32]byte{h:=sha256.New();var n [8]byte;add:=func(b []byte){binary.LittleEndian.PutUint64(n[:],uint64(len(b)));h.Write(n[:]);h.Write(b)};binary.LittleEndian.PutUint64(n[:],uint64(version));h.Write(n[:]);add([]byte(d.ID));add([]byte(d.Kind));for _,r:=range d.Sponsor.Effects{add(r)};var out [32]byte;copy(out[:],h.Sum(nil));return out}
func p03Same(e *p03Entry,d Definition)bool{if e.Version!=RulesVersion||e.ID!=d.ID||e.Kind!=d.Kind||len(e.Raw)!=len(d.Sponsor.Effects){return false};for i,r:=range e.Raw{if !bytes.Equal(r,d.Sponsor.Effects[i]){return false}};return true}
func p03Raw(b json.RawMessage)json.RawMessage{if b==nil{return nil};c:=make(json.RawMessage,len(b));copy(c,b);return c}
func p03CloneEffect(e SponsorEffect)SponsorEffect{c:=e;c.Trigger=p03Raw(e.Trigger);c.Count=p03Raw(e.Count);c.Reveal=p03Raw(e.Reveal);if e.Conditions!=nil{c.Conditions=make([]SponsorCondition,len(e.Conditions));copy(c.Conditions,e.Conditions);for i:=range c.Conditions{c.Conditions[i].Left=p03Raw(e.Conditions[i].Left)}};if e.Resources!=nil{c.Resources=make(map[string]int,len(e.Resources));for k,v:=range e.Resources{c.Resources[k]=v}};if e.Compute!=nil{c.Compute=make(map[string]json.RawMessage,len(e.Compute));for k,v:=range e.Compute{c.Compute[k]=p03Raw(v)}};if e.Gains!=nil{c.Gains=make([]SponsorEffect,len(e.Gains));for i,v:=range e.Gains{c.Gains[i]=p03CloneEffect(v)}};return c}
// Conservative retained-object estimate, not an exact Go heap/RSS measurement.
func p03Size(v reflect.Value)uint64{if !v.IsValid(){return 0};n:=uint64(v.Type().Size());switch v.Kind(){case reflect.String:n+=uint64(v.Len());case reflect.Slice:for i:=0;i<v.Len();i++{n+=p03Size(v.Index(i))};case reflect.Map:it:=v.MapRange();for it.Next(){n+=32+p03Size(it.Key())+p03Size(it.Value())};case reflect.Struct:for i:=0;i<v.NumField();i++{n+=p03Size(v.Field(i))}};return n}
func p03Get(d Definition)(*p03Entry,error){key:=p03Identity(RulesVersion,d);p03Store.Lock();e,ok:=p03Store.Items[key];if ok&&p03Same(e,d){p03Store.Stats.Hits++;p03Store.Unlock();return e,nil};p03Store.Stats.Misses++;p03Store.Stats.ParseCalls++;p03Store.Unlock();effects,err:=sponsorEffectsUncached(d);if err!=nil{return nil,err};entry:=&p03Entry{Version:RulesVersion,ID:d.ID,Kind:d.Kind,Effects:effects,Raw:make([]json.RawMessage,len(d.Sponsor.Effects))};var rawBytes uint64;for i,r:=range d.Sponsor.Effects{entry.Raw[i]=p03Raw(r);rawBytes+=uint64(len(r))};size:=p03Size(reflect.ValueOf(entry.Effects))+p03Size(reflect.ValueOf(entry.Raw))+256;p03Store.Lock();defer p03Store.Unlock();if old,found:=p03Store.Items[key];found{if p03Same(old,d){return old,nil};p03Store.Stats.Bypasses++;return entry,nil};if len(p03Store.Items)>=p03MaxEntries||size+p03Store.Stats.EstimatedRetainedBytes>p03MaxEstimatedBytes{p03Store.Stats.Bypasses++;return entry,nil};p03Store.Items[key]=entry;p03Store.Stats.EstimatedRetainedBytes+=size;p03Store.Stats.RawInputBytes+=rawBytes;return entry,nil}
func sponsorEffects(d Definition)([]SponsorEffect,error){if !p03Enabled{return sponsorEffectsUncached(d)};e,err:=p03Get(d);if err!=nil{return nil,err};start:=time.Now();out:=make([]SponsorEffect,len(e.Effects));for i,v:=range e.Effects{out[i]=p03CloneEffect(v)};elapsed:=uint64(time.Since(start).Nanoseconds());p03Store.Lock();p03Store.Stats.DefensiveCopies++;p03Store.Stats.CopyNanoseconds+=elapsed;p03Store.Unlock();return out,nil}
func sponsorProgram(d Definition)error{if !p03Enabled{return sponsorProgramUncached(d)};if d.Kind!="sponsor"{return fmt.Errorf("%s 不是赞助商牌",d.ID)};e,err:=p03Get(d);if err!=nil{return err};e.Mu.Lock();defer e.Mu.Unlock();p03Store.Lock();if e.Valid{p03Store.Stats.ValidationHits++;p03Store.Unlock();return nil};p03Store.Stats.ValidationCalls++;p03Store.Unlock();if err=p03ValidateProgram(d,e.Effects);err!=nil{return err};e.Valid=true;return nil}

func p03ValidateProgram(d Definition,es []SponsorEffect)error{
	for _, e := range es {
		if d.ID == "280" && (e.Op == "suppress_placement_bonuses" && e.when() == "continuous" || e.Op == "optional_relocate_buildings" && e.when() == "on_play") {
			continue
		}
		if e.Op == "immunity" && d.ID == "225" && e.when() == "continuous" {
			// Attack selection reads current ownership of 225. Existing attack
			// markers are not erased or made inactive by admitting this sponsor.
			continue
		}
		if !contains([]string{"optional_choose_one", "special_enclosure_capacity", "ordered_optional_choices", "allow_cover_terrain", "ignore_terrain_adjacency_requirements", "choose_extra_uncovered_map_bonus", "optional_expand_standard_enclosure", "optional_duplicate_built_definition", "choose_and_store", "prohibit_play", "place_card_tokens", "optional_spend_card_token_as_icon", "optional_spend_token_and_play_sponsor", "donation_money_discount", "optional_donate", "search_discard", "find_person_sponsor", "gain", "gain_resources", "paired_gains", "choose_card_source", "optional_build", "optional_tuck_from_hand", "optional_move_action_card", "hire_association_worker", "place_unique_building", "draw_keep_discard", "optional_sell_hand_cards", "hunter", "mark_display_animal", "replace_task_strength", "allow_repeat_support", "discount_animal_cost", "waive_one_animal_requirement", "override_effective_enclosure_size"}, e.Op) {
			return fmt.Errorf("赞助商 %s 的 %s 尚未接入", d.ID, e.Op)
		}
		when := e.when()
		event := e.event()
		if when == "" && !contains([]string{"main_animals_action_plays_completed", "placement_bonus_gained_from_covering_hex", "building_placed", "build_action_placements_completed", "animal_played", "person_sponsor_played", "before_support_project", "icons_added", "hex_covered", "conservation_project_supported"}, event.Event) {
			return fmt.Errorf("赞助商 %s 的触发 %s 尚未接入", d.ID, event.Event)
		}
		if when != "" && !contains([]string{"after_all_other_endgame_appeal", "on_play", "break_income", "game_end", "continuous"}, when) {
			return fmt.Errorf("赞助商时序 %s 尚未接入", when)
		}
		for _, expr := range []json.RawMessage{e.Count, e.Reveal} {
			if err := validateSponsorExpression(expr); err != nil {
				return fmt.Errorf("赞助商 %s: %w", d.ID, err)
			}
		}
		for _, expr := range e.Compute {
			if err := validateSponsorExpression(expr); err != nil {
				return err
			}
		}
		for _, c := range e.Conditions {
			if !contains([]string{"gte", "all_buildable_hexes_covered", "all_border_buildable_hexes_covered", "all_remaining_terrain_hexes_connected", "all_placement_bonus_hexes_covered"}, c.Op) {
				return fmt.Errorf("赞助商条件 %s 尚未接入", c.Op)
			}
			if c.Op == "gte" {
				if err := validateSponsorExpression(c.Left); err != nil {
					return err
				}
			}
		}
	}
	return nil
}