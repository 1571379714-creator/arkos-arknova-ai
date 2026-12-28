//go:build fastclone

package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

// Populate all state types, including effect queues, nested maps and pointers;
// comparing only ordinary game starts would miss most aliasing hazards.
func fillCloneFixture(v reflect.Value, depth int) {
	if depth > 8 {
		return
	}
	if v.Type() == reflect.TypeOf(json.RawMessage{}) {
		v.SetBytes([]byte(`{"op":"gain"}`))
		return
	}
	switch v.Kind() {
	case reflect.Struct:
		for i := 0; i < v.NumField(); i++ {
			if v.Field(i).CanSet() {
				fillCloneFixture(v.Field(i), depth+1)
			}
		}
	case reflect.Pointer:
		v.Set(reflect.New(v.Type().Elem()))
		fillCloneFixture(v.Elem(), depth+1)
	case reflect.Slice:
		v.Set(reflect.MakeSlice(v.Type(), 1, 1))
		fillCloneFixture(v.Index(0), depth+1)
	case reflect.Map:
		v.Set(reflect.MakeMap(v.Type()))
		k := reflect.New(v.Type().Key()).Elem()
		value := reflect.New(v.Type().Elem()).Elem()
		fillCloneFixture(k, depth+1)
		fillCloneFixture(value, depth+1)
		v.SetMapIndex(k, value)
	case reflect.String:
		v.SetString("fixture")
	case reflect.Bool:
		v.SetBool(true)
	case reflect.Int, reflect.Int64:
		v.SetInt(3)
	case reflect.Uint64:
		v.SetUint(9)
	case reflect.Float64:
		v.SetFloat(2.5)
	}
}

func assertCloneIndependent(t *testing.T, a, b reflect.Value) {
	t.Helper()
	if a.Kind() != b.Kind() {
		t.Fatal("type mismatch")
	}
	switch a.Kind() {
	case reflect.Struct:
		for i := 0; i < a.NumField(); i++ {
			assertCloneIndependent(t, a.Field(i), b.Field(i))
		}
	case reflect.Pointer:
		if !a.IsNil() {
			if a.Pointer() == b.Pointer() {
				t.Fatalf("shared pointer %s", a.Type())
			}
			assertCloneIndependent(t, a.Elem(), b.Elem())
		}
	case reflect.Slice:
		if a.Len() > 0 {
			if a.Pointer() == b.Pointer() {
				t.Fatalf("shared slice %s", a.Type())
			}
			for i := 0; i < a.Len(); i++ {
				assertCloneIndependent(t, a.Index(i), b.Index(i))
			}
		}
	case reflect.Map:
		if !a.IsNil() {
			if a.Pointer() == b.Pointer() {
				t.Fatalf("shared map %s", a.Type())
			}
			for _, k := range a.MapKeys() {
				assertCloneIndependent(t, a.MapIndex(k), b.MapIndex(k))
			}
		}
	}
}

func TestTypedCloneJSONParityAndIsolation(t *testing.T) {
	synthetic := &State{}
	fillCloneFixture(reflect.ValueOf(synthetic).Elem(), 0)
	raw, err := os.ReadFile("testdata/strategy_shark_stall.json")
	if err != nil {
		t.Fatal(err)
	}
	shark := &State{}
	if err = json.Unmarshal(raw, shark); err != nil {
		t.Fatal(err)
	}
	for _, s := range []*State{speedScene(t), shark, synthetic} {
		raw, _ := json.Marshal(s)
		var normalized State
		if err = json.Unmarshal(raw, &normalized); err != nil {
			t.Fatal(err)
		}
		got := Clone(s)
		if !reflect.DeepEqual(got, &normalized) {
			t.Fatal("typed clone differs from JSON clone")
		}
		assertCloneIndependent(t, reflect.ValueOf(normalized), reflect.ValueOf(*got))
	}
}

func TestPlacementMemoReturnsIndependentGeometry(t *testing.T) {
	resetPlacementCache()
	p := strategyPlacementPerformancePlayer(t, "0", true, false)
	shape := BuildingShape("enclosure", 3)
	want := strategyPlacementsUncached(&p, shape, true, 5)
	a := strategyPlacements(&p, shape, true, 5)
	a[0][0].Q = 999
	if got := strategyPlacements(&p, shape, true, 5); !reflect.DeepEqual(got, want) {
		t.Fatal("cache geometry mutated")
	}
	p.Played = []string{"219"}
	if got := strategyPlacements(&p, shape, true, 5); !reflect.DeepEqual(got, strategyPlacementsUncached(&p, shape, true, 5)) {
		t.Fatal("terrain key omitted")
	}
}
