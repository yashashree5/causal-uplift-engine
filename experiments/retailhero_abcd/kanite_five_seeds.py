"""Run the matched five-seed KANITE replication alongside the original X5 experiment."""

import kanite
from chaun_config import SEEDS

if __name__ == "__main__":
    kanite.OUT = kanite.OUT.with_name("retailhero_kanite_five_seeds")
    kanite.SEEDS = list(SEEDS)
    kanite.main()
