package main

import "testing"

func TestNegotiateStaysInsideBothBudgets(t *testing.T) {
	for bits, m := range precisions {
		for mini := m.miniFixed + layers*m.dense + m.minCache; mini < 48000; mini += 777 {
			for far := m.farFixed + layers*m.dense + m.minCache; far < 60000; far += 777 {
				s := negotiate(bits, mini, far)
				if s.Layer < 2 || s.Layer > layers-1 {
					t.Fatalf("%d bits, %d and %d MiB: layer %d", bits, mini, far, s.Layer)
				}
				if use := s.MiniCacheMiB + m.miniFixed + s.Layer*m.dense; use > mini {
					t.Fatalf("%d bits: the mini needs %d MiB of %d: %+v", bits, use, mini, s)
				}
				if use := s.FarCacheMiB + m.farFixed + (layers-s.Layer)*m.dense; use > far {
					t.Fatalf("%d bits: the other Mac needs %d MiB of %d: %+v", bits, use, far, s)
				}
			}
		}
	}
}

func TestEverythingFitsWhenItCan(t *testing.T) {
	s := negotiate(4, 12000, 16384)
	if m := precisions[4]; s.MiniCacheMiB < s.Layer*m.experts || s.FarCacheMiB < (layers-s.Layer)*m.experts {
		t.Errorf("some experts would be read from disk: %+v", s)
	}
}

func TestAFullMacGetsNoWork(t *testing.T) {
	for bits, m := range precisions {
		for _, far := range []int{0, m.farFixed, m.farFixed + layers*m.dense + m.minCache - 1} {
			if s := negotiate(bits, 12000, far); s.Layer != layers || s.FarCacheMiB != 0 {
				t.Errorf("%d MiB: %+v", far, s)
			}
		}
	}
	if b := budgetMiB(32768, 25); b != 0 {
		t.Errorf("a Mac with 25%% free offered %d MiB", b)
	}
}
