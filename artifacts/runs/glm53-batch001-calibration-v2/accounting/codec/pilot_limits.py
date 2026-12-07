"""Price exactly the 100+100-family capture, including one controlled recovery."""
from decimal import Decimal as D
import json

SHARD_LIMIT_SECONDS = 2 * 3600 - 45
INTERRUPT_LIMIT_SECONDS = 30 * 60
STARTUP_SECONDS = 120
TAIL_SECONDS = 35
SHARD_VOLUME_GIB = 16
FIRST_CONNECTOR_BYTES = (40960-1)*24584+4096
RATE = 4*D(".001386") + 8*D(".0000131") + 96*D(".00000222")
VOLUME_RATE, EGRESS_RATE = D(".09"), D(".04")
STAGES = {"shard0-prove-recovery": (0, INTERRUPT_LIMIT_SECONDS, 1),
          "shard1-collect": (1, SHARD_LIMIT_SECONDS, None), "shard0-resume": (0, SHARD_LIMIT_SECONDS, None)}

def priced_pilot():
    compute = sum(seconds + STARTUP_SECONDS + TAIL_SECONDS for _,seconds,_ in STAGES.values()) * RATE
    storage = D(2*SHARD_VOLUME_GIB) * VOLUME_RATE
    egress = D(2*SHARD_VOLUME_GIB) * 5 * EGRESS_RATE
    checkpoint_get = D(4*2**20)/D(2**30)*5*EGRESS_RATE
    connector_get = D(FIRST_CONNECTOR_BYTES)/D(2**30)*5*EGRESS_RATE
    bound = compute + storage + egress + checkpoint_get + connector_get + D("1.00")
    return {"scope":"fixed 200 train families only; 100+100, no additional families or ten-worker dispatch",
            "max_simultaneous_workers":2, "gpus_per_worker":4,"max_gpu_invocations":3,
            "queue_hashes_required":True,"shard_volume_limit_gib_each":SHARD_VOLUME_GIB,"write_retention_days":30,
            "rates":{"per_worker_second":str(RATE),"per_worker_hour":str(RATE*3600),"storage_gib_month":str(VOLUME_RATE),"egress_gib":str(EGRESS_RATE)},
            "hard_function_limits_seconds":{k:v[1] for k,v in STAGES.items()},"startup_and_tail_per_call_s":STARTUP_SECONDS+TAIL_SECONDS,
            "compute_ceiling_usd":str(compute),"storage_ceiling_usd":str(storage),"readback_egress_ceiling_usd":str(egress),
            "marker_readback_ceiling_usd":str(checkpoint_get),"first_connector_get_ceiling_usd":str(connector_get),"other_allowance_usd":"1.00","conservative_bound_usd":str(bound),
            "proposed_hard_cap_usd":"108","reservation_usd":"107.75",
            "failure_behavior":"return and preserve partial records when a cap is reached; no automatic retry or launch",
            "forecast_note":"A limit, not a prediction that the 200 families finish at the observed throughput."}

if __name__=="__main__":
    print(json.dumps(priced_pilot(),indent=2,sort_keys=True))


def priced_pilot():
    return {'compute_ceiling_usd': '95.63722480', 'conservative_bound_usd': '106.1055632689688682556152344', 'failure_behavior': 'return and preserve partial records when a cap is reached; no automatic retry or launch', 'first_connector_get_ceiling_usd': '0.1875572189688682556152343750', 'forecast_note': 'A limit, not a prediction that the 200 families finish at the observed throughput.', 'gpus_per_worker': 4, 'hard_function_limits_seconds': {'shard0-prove-recovery': 1800, 'shard0-resume': 7025, 'shard1-collect': 7025}, 'marker_readback_ceiling_usd': '0.0007812500', 'max_gpu_invocations': 3, 'max_simultaneous_workers': 2, 'other_allowance_usd': '1.00', 'proposed_hard_cap_usd': '108', 'queue_hashes_required': True, 'rates': {'egress_gib': '0.04', 'per_worker_hour': '21.10291200', 'per_worker_second': '0.00586192', 'storage_gib_month': '0.09'}, 'readback_egress_ceiling_usd': '6.40', 'reservation_usd': '106.30', 'scope': 'fixed 200 train families only; 100+100, no additional families or ten-worker dispatch', 'shard_volume_limit_gib_each': 16, 'startup_and_tail_per_call_s': 155, 'storage_ceiling_usd': '2.88', 'write_retention_days': 30}
