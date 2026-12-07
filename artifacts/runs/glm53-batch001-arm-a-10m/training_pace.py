"""Project the remaining single-worker time from a reopened rolling checkpoint."""

import json
import math
from datetime import datetime,UTC
from prepare_input import RUN, load, publish, verify


def workload(step):
    rs=load(RUN/"inputs/native-capture.json")["records"]
    exposure_ceiling=10_000_000
    total_blocks=total_context_rows=read_blocks=read_context_rows=used=seen=0
    for r in rs:
        positions=min(r["output_len"],exposure_ceiling-used)
        if positions<=0:break
        blocks=(positions+7)//8; context=r["prompt_len"]+r["output_len"]-1
        take=min(blocks,max(0,step*16-read_blocks))
        read_blocks+=take;read_context_rows+=take*context
        total_blocks+=blocks;total_context_rows+=blocks*context
        seen+=min(positions,take*8)
        used+=positions
    return read_blocks,read_context_rows,total_blocks,total_context_rows,seen


def summarize(threshold):
    root=RUN/"control/train-01"; first=load(root/"observed-at-least-1.json")
    measured=load(root/f"observed-at-least-{threshold}.json");ticket=load(root/"intent.json")
    step=measured["step"]; sb,sm,_,_,spos=workload(first["step"]);nb,nm,total,totm,npos=workload(step)
    seconds=measured["elapsed_seconds"]-first["elapsed_seconds"]
    verify(first["call_id"]==measured["call_id"] and npos==measured["tokens_seen"] and spos==first["tokens_seen"] and seconds>0,"Timing cursor mismatch")
    hourly=(.001386+ticket["cpu"]*.0000131+ticket["ram_gib"]*.00000222)*3600
    block_h=seconds*(total-nb)/(nb-sb)/3600; row_h=seconds*(totm-nm)/(nm-sm)/3600
    available=(ticket["expires"]-measured["utc_unix"])/3600
    report={"call_id":first["call_id"],"from_step":first["step"],"to_step":step,
        "actual_step":step,"actual_timespan_seconds":seconds,"optimizer_exposures_in_interval":npos-spos,"actual_positions_per_second":(npos-spos)/seconds,
        "readback_rolling_checkpoint_step":measured["independently_read_rolling_step"],"readback_rolling_checkpoint_exposures":measured["independently_read_rolling_exposures"],
        "observed_mean_context_rows_per_block":(nm-sm)/(nb-sb),"remaining_mean_context_rows_per_block":(totm-nm)/(total-nb),
        "projected_remaining_hours_if_cost_per_block_constant":block_h,"projected_remaining_hours_if_cost_per_context_row_constant":row_h,
        "funded_remaining_hours_at_observation":available,"list_price_usd_per_trainer_hour":hourly,
        "interpretation":"Both projections include rolling checkpoint overhead in the measured interval. They are sensitivity scenarios, not guaranteed finish times."}
    publish(root/f"pace-at-{threshold}.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    import sys
    summarize(int(sys.argv[1]))
