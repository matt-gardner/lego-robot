"""Summarize measured CPU-only overlap without adding nested/overlapping spans."""
import argparse
import json
from pathlib import Path
import statistics as stats


def summarize(data):
    conditions = []
    for value in data['conditions']:
        rows = value['rows']
        children = [v for row in rows for v in row['child'].values()]
        responses = [v for row in rows for v in row['parent_responses'].values()]
        probes = value['transport_only_probes']
        rss = value['rss_after_barriers_bytes']
        conditions.append(dict(label=value['label'], mode=value['mode'],
            startup_s=value['startup_s'], condition_wall_s=value['condition_wall_s'],
            barrier_mean_ms=1000*stats.mean(r['barrier_s'] for r in rows),
            first_two_barrier_mean_ms=1000*stats.mean(r['barrier_s'] for r in rows[:2]),
            steady_last_ten_barrier_mean_ms=1000*stats.mean(r['barrier_s'] for r in rows[2:]),
            audit_digest_proof_total_s=sum(r['audit_digest_proof_s'] for r in rows),
            child_step_mean_ms=1000*stats.mean(c['step_s'] for c in children),
            child_gather_mean_ms=1000*stats.mean(c['gather_s'] for c in children),
            response_encode_mean_ms=1000*stats.mean(c['response_write']['encode_s'] for c in children),
            response_pipe_write_flush_mean_ms=1000*stats.mean(c['response_write']['write_flush_s'] for c in children),
            parent_response_decode_mean_ms=1000*stats.mean(c['decode_s'] for c in responses),
            response_bytes_mean=stats.mean(c['bytes'] for c in responses),
            response_bytes_max=max(c['bytes'] for c in responses),
            state_bytes_mean=stats.mean(v for r in rows for v in r['state_bytes'].values()),
            history_bytes_mean=stats.mean(v for r in rows for v in r['history_bytes'].values()),
            child_step_interval_overlap_total_s=sum(r['step_overlap_s'] for r in rows),
            child_load_ms=[1000*r['value']['load_s'] for r in value['ready']],
            child_peak_rss_bytes=max(c['peak_rss_bytes'] for c in children),
            children_current_rss_bytes=[rss[str(pid)] for pid in value['child_pids']],
            parent_current_rss_bytes=rss[str(value['parent_pid'])],
            parent_peak_rss_bytes=value['parent_peak_rss_bytes'],
            transport_only_roundtrip_median_ms=1000*stats.median(p['roundtrip_s'] for p in probes),
            transport_only_roundtrip_p95_ms=1000*sorted(p['roundtrip_s'] for p in probes)[int(.95*(len(probes)-1))],
            transport_request_encode_mean_ms=1000*stats.mean(p['request']['encode_s'] for p in probes),
            transport_child_request_decode_mean_ms=1000*stats.mean(p['child']['request_read']['decode_s'] for p in probes),
            transport_response_encode_mean_ms=1000*stats.mean(p['child']['response_write']['encode_s'] for p in probes),
            transport_parent_response_decode_mean_ms=1000*stats.mean(p['response']['decode_s'] for p in probes),
            # Residual includes framing, validation, telemetry frame, timers and
            # scheduler/pipe handoff; NOT falsely labelled pure wire latency.
            transport_residual_mean_ms=1000*stats.mean(p['roundtrip_s']-
                p['request']['encode_s']-p['child']['request_read']['decode_s']-
                p['child']['response_write']['encode_s']-p['response']['decode_s'] for p in probes)))
    serial = stats.mean(c['barrier_mean_ms'] for c in conditions if c['mode'] == 'serial')
    parallel = stats.mean(c['barrier_mean_ms'] for c in conditions if c['mode'] == 'parallel')
    return dict(scope=data['scope'], exact=data['all_initial_and_post_barrier_digests_exact'],
                conditions=conditions, serial_two_env_barrier_mean_ms=serial,
                parallel_two_env_barrier_mean_ms=parallel,
                observed_cpu_barrier_speedup=serial/parallel,
                observed_cpu_barrier_reduction_percent=100*(1-parallel/serial),
                observed_cpu_barrier_saving_ms=serial-parallel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurement', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.measurement.read_text()))
    text = json.dumps(result, indent=2)+'\n'
    if args.output:
        args.output.write_text(text)
    print(text)
