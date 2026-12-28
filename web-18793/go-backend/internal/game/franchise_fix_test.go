package game
import "testing"
func TestFranchiseExistingKioskRequirement(t *testing.T){s:=sponsorScene(t,"265");d,e:=s.definition("265");if e!=nil{t.Fatal(e)};s.Players[0].Enclosures=nil;if s.sponsorRequirements(&s.Players[0],d)==nil{t.Fatal("missing kiosk accepted")};s.Players[1].Enclosures=[]Enclosure{{Kind:"kiosk"}};if s.sponsorRequirements(&s.Players[0],d)==nil{t.Fatal("opponent kiosk accepted")};s.Players[0].Enclosures=[]Enclosure{{Kind:"kiosk"}};if e=s.sponsorRequirements(&s.Players[0],d);e!=nil{t.Fatal(e)}}
