from runners.cogntke_runner import CognTKESyntheticRunner
from runners.dimnet_runner import DiMNetSyntheticRunner
from runners.edgebank_runner import EdgeBankSyntheticRunner
from runners.oracle_runner import OracleSyntheticRunner
from runners.recurrency_baseline_runner import RecurrencyBaselineSyntheticRunner
from runners.regcn_runner import RegcnSyntheticRunner
from runners.registry import register_runner
from runners.timetraveler_runner import TimeTravelerSyntheticRunner
from runners.tlogic_runner import TLogicSyntheticRunner

register_runner("regcn", RegcnSyntheticRunner)
register_runner("tlogic", TLogicSyntheticRunner)
register_runner("recurrency_baseline", RecurrencyBaselineSyntheticRunner)
register_runner("cogntke", CognTKESyntheticRunner)
register_runner("dimnet", DiMNetSyntheticRunner)
register_runner("edgebank", EdgeBankSyntheticRunner)
register_runner("timetraveler", TimeTravelerSyntheticRunner)
register_runner("oracle", OracleSyntheticRunner)

__all__ = [
    "CognTKESyntheticRunner",
    "DiMNetSyntheticRunner",
    "EdgeBankSyntheticRunner",
    "OracleSyntheticRunner",
    "RecurrencyBaselineSyntheticRunner",
    "RegcnSyntheticRunner",
    "TimeTravelerSyntheticRunner",
    "TLogicSyntheticRunner",
]
