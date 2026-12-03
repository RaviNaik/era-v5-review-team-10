"""Gate for v5/ckpt/run_state.py (RunState passthrough, scalar_gate, SIGTERM flag). CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_run_state.py"""
import os, signal, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.ckpt import run_state as R


class FakeLoader:
    def __init__(self): self.n = 0; self.skipped = 0
    def state_dict(self): return {"n": self.n}
    def load_state_dict(self, s): self.n = s["n"]
    def next_batch_id(self): return {"position": self.n}
    def next(self): self.n += 1; return self.n
    def add_skip(self, k): self.skipped += k


class FakePeaks:
    def __init__(self): self.v = {"lr": 1.0}; self.cfg = None
    def state_dict(self): return dict(self.v)
    def load_state_dict(self, s, config_peaks=None): self.v = dict(s); self.cfg = config_peaks


def test_run_state_round_trip_goes_through_both_parts():
    a = R.RunState(FakeLoader(), FakePeaks(), config_peaks={"lr": 2.0}); a.next(); a.next(); a.add_skip(3)
    st = a.state_dict(); b = R.RunState(FakeLoader(), FakePeaks(), config_peaks={"lr": 2.0}); b.load_state_dict(st)
    assert b.loader.n == 2 and b.peaks.v == {"lr": 1.0} and b.peaks.cfg == {"lr": 2.0} and a.next_batch_id() == {"position": 2}


def test_scalar_gate_names_the_changed_key():
    before = [{"name": "muon", "lr": 0.02, "betas": [0.9, 0.95]}, {"name": "adamw", "lr": 3e-4}]
    assert R.scalar_gate(before, [dict(g) for g in before]) == []
    after = [dict(before[0], lr=0.01), dict(before[1])]
    p = R.scalar_gate(before, after); assert len(p) == 1 and "key lr" in p[0] and "muon" in p[0]
    assert "group count" in R.scalar_gate(before, before[:1])[0]
    assert any("missing" in x for x in R.scalar_gate([{"name": "g", "a": 1}], [{"name": "g"}]))


def test_sigterm_sets_the_flag_only():
    old = signal.getsignal(signal.SIGTERM)
    try:
        f = R.install_sigterm(); assert f.requested is False
        os.kill(os.getpid(), signal.SIGTERM); assert f.requested is True
    finally:
        signal.signal(signal.SIGTERM, old)


class FakeOpt:
    """The Optimizers wrapper shape group_scalars reads: .named = [(name, optimizer)], optimizer.param_groups."""
    def __init__(self, *groups):
        inner = type("O", (), {"param_groups": [dict(g, params=[]) for g in groups]})()
        self.named = [("opt", inner)]
        self.groups = inner.param_groups


def test_scalar_gate_treats_nan_as_equal_to_itself():
    g = [{"name": "adamw", "eps": float("nan"), "betas": [0.9, float("nan")]}]
    assert R.scalar_gate(g, [dict(g[0])]) == []
    assert R.scalar_gate(g, [dict(g[0], eps=1e-8)])  # a real change is still reported


def test_scalar_gate_ignores_tuple_versus_list_at_any_depth():
    saved = R.group_scalars(FakeOpt({"name": "muon", "ns": ((3.4, -4.7, 2.0),)}))
    restored = R.group_scalars(FakeOpt({"name": "muon", "ns": [[3.4, -4.7, 2.0]]}))
    assert R.scalar_gate(saved, restored) == []
    changed = R.group_scalars(FakeOpt({"name": "muon", "ns": [[3.4, -4.7, 2.1]]}))
    assert len(R.scalar_gate(saved, changed)) == 1


def test_group_scalars_is_a_copy_not_a_reference():
    import torch
    lr = torch.tensor(1e-3)
    opt = FakeOpt({"name": "g", "milestones": [1, 2], "lr": lr})
    snap = R.group_scalars(opt)
    opt.groups[0]["milestones"].append(99); lr.fill_(0.5)
    assert snap[0]["milestones"] == [1, 2] and abs(snap[0]["lr"] - 1e-3) < 1e-9
    assert len(R.scalar_gate(snap, R.group_scalars(opt))) == 2  # both later changes are visible to the gate


def test_load_state_dict_with_a_missing_key_changes_nothing():
    rs = R.RunState(FakeLoader(), FakePeaks()); rs.loader.n = 5
    for bad in ({"loader": {"n": 9}}, {"lr_peaks": {"lr": 3.0}}):
        try:
            rs.load_state_dict(bad); raise AssertionError("expected a KeyError")
        except KeyError as e:
            assert "lr_peaks" in str(e) or "loader" in str(e)
        assert rs.loader.n == 5 and rs.peaks.v == {"lr": 1.0}


def test_loader_is_rolled_back_when_the_peaks_refuse_the_state():
    class RefusingPeaks(FakePeaks):
        def load_state_dict(self, s, config_peaks=None): raise ValueError("config peaks differ")
    rs = R.RunState(FakeLoader(), RefusingPeaks()); rs.loader.n = 5
    try:
        rs.load_state_dict({"loader": {"n": 9}, "lr_peaks": {"lr": 3.0}}); raise AssertionError("expected a ValueError")
    except ValueError:
        pass
    assert rs.loader.n == 5


def test_rollback_works_when_the_loader_hands_out_its_live_state():
    class LiveLoader:
        def __init__(self): self.st = {"n": 5}
        def state_dict(self): return self.st                      # the live dict, not a copy
        def load_state_dict(self, s): self.st["n"] = s["n"]       # loads in place
    class RefusingPeaks(FakePeaks):
        def load_state_dict(self, s, config_peaks=None): raise ValueError("config peaks differ")
    rs = R.RunState(LiveLoader(), RefusingPeaks())
    try:
        rs.load_state_dict({"loader": {"n": 9}, "lr_peaks": {}}); raise AssertionError("expected a ValueError")
    except ValueError:
        pass
    assert rs.loader.st["n"] == 5


def test_ignore_skips_scheduler_bookkeeping_keys_only():
    saved = [{"name": "adamw", "lr": 3e-4, "initial_lr": 3e-4}]
    restored = [{"name": "adamw", "lr": 3e-4}]
    assert len(R.scalar_gate(saved, restored)) == 1                     # by default the missing key is reported
    assert R.scalar_gate(saved, restored, ignore=("initial_lr",)) == []
    assert len(R.scalar_gate(saved, [{"name": "adamw", "lr": 1e-4}], ignore=("initial_lr",))) == 1   # a real change is still seen


def test_exit_retry_is_defined_as_the_documented_75():
    assert R.EXIT_RETRY == 75 and "EXIT_RETRY (75)" in R.__doc__


def test_install_sigterm_keeps_the_old_handler_and_restore_puts_it_back():
    old = signal.getsignal(signal.SIGTERM)
    marker = lambda s, f: None
    signal.signal(signal.SIGTERM, marker)
    try:
        f = R.install_sigterm(); assert f.previous is marker and signal.getsignal(signal.SIGTERM) == f._handler
        f.restore(); assert signal.getsignal(signal.SIGTERM) is marker and f.previous is None
        f.restore()                                                          # a second restore changes nothing
        assert signal.getsignal(signal.SIGTERM) is marker
    finally:
        signal.signal(signal.SIGTERM, old)


def test_a_second_install_with_the_same_flag_keeps_the_first_previous_handler():
    old = signal.getsignal(signal.SIGTERM)
    marker = lambda s, f: None
    signal.signal(signal.SIGTERM, marker)
    try:
        f = R.install_sigterm(); R.install_sigterm(f)
        f.restore(); assert signal.getsignal(signal.SIGTERM) is marker
    finally:
        signal.signal(signal.SIGTERM, old)
