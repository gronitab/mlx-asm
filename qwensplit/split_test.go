package main

import (
	"fmt"
	"testing"
)

// twoMacs is negotiate as it was before MLXASM-6, for one helper. Two Macs must split as before.
func twoMacs(bits, miniMiB, farMiB int) (k, miniCache, farCache int) {
	m := precisions[bits]
	k = layers
	if enoughForFar(m, farMiB) {
		mini := max(0, (miniMiB-m.miniFixed)/(m.experts+m.dense))
		far := (farMiB - m.farFixed) / (m.experts + m.dense)
		if mini+far >= layers {
			k = max(mini, layers-far)
		} else {
			k = (layers*mini + (mini+far)/2) / (mini + far)
		}
		k = min(max(k, 2), layers-1)
	}
	cache := func(budget, fixed, n int) int {
		return max(m.minCache, min(budget-fixed-n*m.dense, n*m.experts+64))
	}
	miniCache = cache(miniMiB, m.miniFixed, k)
	if k < layers {
		farCache = cache(farMiB, m.farFixed, layers-k)
	}
	return
}

func TestTwoMacsSplitAsBefore(t *testing.T) {
	for bits, m := range precisions {
		for mini := m.miniFixed + layers*m.dense + m.minCache; mini < 48000; mini += 777 {
			for far := 0; far < 60000; far += 777 {
				k, mc, fc := twoMacs(bits, mini, far)
				s, h := negotiate(bits, mini, far)
				if s.Layer != k || s.MiniCacheMiB != mc || h[0].FarCacheMiB != fc || (k < layers && (h[0].Layer != k || h[0].End != layers)) {
					t.Fatalf("%d bits, %d and %d MiB: %+v %+v, and before: %d %d %d", bits, mini, far, s, h[0], k, mc, fc)
				}
			}
		}
	}
}

// check says what is wrong with a chain: the layers must follow without a gap, and each Mac must
// stay inside its budget.
func check(bits, mini int, far []int, s share, h []share) error {
	m := precisions[bits]
	if use := s.MiniCacheMiB + m.miniFixed + s.Layer*m.dense; use > mini {
		return fmt.Errorf("the mini needs %d MiB of %d", use, mini)
	}
	if s.Layer == layers {
		return nil
	}
	if s.Layer < 2 {
		return fmt.Errorf("the mini runs %d layers", s.Layer)
	}
	at := s.Layer
	for at < layers {
		found := false
		for i, p := range h {
			if p.Layer == at {
				if p.End <= p.Layer {
					return fmt.Errorf("helper %d runs layers %d to %d", i, p.Layer, p.End)
				}
				if use := p.FarCacheMiB + m.farFixed + (p.End-p.Layer)*m.dense; use > far[i] {
					return fmt.Errorf("helper %d needs %d MiB of %d", i, use, far[i])
				}
				at, found = p.End, true
				break
			}
		}
		if !found {
			return fmt.Errorf("nobody runs layer %d", at)
		}
	}
	return nil
}

func TestManyMacsStayInsideTheirBudgets(t *testing.T) {
	for bits, m := range precisions {
		least := m.farFixed + layers*m.dense + m.minCache
		for mini := m.miniFixed + layers*m.dense + m.minCache; mini < 40000; mini += 1777 {
			for a := least; a < 30000; a += 2333 {
				for b := 0; b < 30000; b += 2777 {
					for _, c := range []int{0, least, 9000} {
						far := []int{a, b, c}
						s, h := negotiate(bits, mini, far...)
						if err := check(bits, mini, far, s, h); err != nil {
							t.Fatalf("%d bits, %d MiB and %v: %v: %+v %+v", bits, mini, far, err, s, h)
						}
					}
				}
			}
		}
	}
}

func TestOnlyTheHelpersThatTheModelNeeds(t *testing.T) {
	m := precisions[4]
	per := m.experts + m.dense
	mini := m.miniFixed + 10*per // room for 10 layers
	big, small := m.farFixed+25*per, m.farFixed+8*per
	s, h := negotiate(4, mini, small, big, small)
	if s.Layer != 10 || h[1].Layer != 10 || h[1].End != 35 || h[0].Layer != 35 || h[0].End != layers || h[2].Layer != layers {
		t.Errorf("the largest helper first, and the third one stays out: %+v %+v", s, h)
	}
	if s, h = negotiate(4, mini, small, small); s.Layer >= layers || h[0].End != h[1].Layer || h[1].End != layers {
		t.Errorf("too small together: each gets a part: %+v %+v", s, h)
	}
	if s, h = negotiate(4, m.miniFixed+50*per, big, big); s.Layer != layers-1 || h[0].Layer != layers-1 || h[1].Layer != layers {
		t.Errorf("a mini with room for all keeps 39 layers, as with two Macs, and needs one helper: %+v %+v", s, h)
	}
}

func TestEverythingFitsWhenItCan(t *testing.T) {
	s, h := negotiate(4, 12000, 16384)
	if m := precisions[4]; s.MiniCacheMiB < s.Layer*m.experts || h[0].FarCacheMiB < (layers-s.Layer)*m.experts {
		t.Errorf("some experts would be read from disk: %+v %+v", s, h)
	}
	m := precisions[4]
	s, h = negotiate(4, 6000, 9500, 9500) // 5, 18 and 18 layers fit
	for i, p := range h {
		if p.Layer < layers && p.FarCacheMiB < (p.End-p.Layer)*m.experts {
			t.Errorf("helper %d would read experts from disk: %+v", i, p)
		}
	}
	if s.MiniCacheMiB < s.Layer*m.experts {
		t.Errorf("the mini would read experts from disk: %+v", s)
	}
}

func TestAFullMacGetsNoWork(t *testing.T) {
	for bits, m := range precisions {
		for _, far := range []int{0, m.farFixed, m.farFixed + layers*m.dense + m.minCache - 1} {
			if s, h := negotiate(bits, 12000, far); s.Layer != layers || h[0].Layer != layers || h[0].FarCacheMiB != 0 {
				t.Errorf("%d MiB: %+v %+v", far, s, h)
			}
		}
	}
	if b := budgetMiB(32768, 25); b != 0 {
		t.Errorf("a Mac with 25%% free offered %d MiB", b)
	}
}
