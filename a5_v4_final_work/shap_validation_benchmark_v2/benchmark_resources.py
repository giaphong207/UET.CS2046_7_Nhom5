"""Observed host diagnostics; provider limits stay distinct and unknown when absent."""
import json,pathlib,shutil

def read_optional(path):
 try:return pathlib.Path(path).read_text().strip()
 except (OSError,UnicodeError):return None

def capture_resources(output,context,benchmark_wall_seconds=None):
 root=pathlib.Path(output);size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and not p.is_symlink())
 mem=read_optional('/proc/meminfo');available=next((x for x in (mem.splitlines() if mem else []) if x.startswith('MemAvailable:')),None)
 cgroup={p:read_optional(p) for p in ['/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current','/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes']}
 usage=shutil.disk_usage(root);metadata=[json.loads(p.read_text()) for p in root.glob('*/[0-9][0-9]_[0-9][0-9]/metadata.json')]
 rss=max((m['peak_rss_bytes'] for m in metadata),default=None)
 limits={'time':context.get('session_time_limit_seconds'),'memory':context.get('provider_memory_limit_bytes'),'output':context.get('output_quota_bytes')}
 observed={'time':benchmark_wall_seconds,'memory':rss,'output':size}
 def reserve_check(kind):
  limit=limits[kind];value=observed[kind]
  if not isinstance(limit,(int,float)) or isinstance(limit,bool) or limit<=0 or value is None:return 'UNKNOWN'
  return 'OBSERVED_BENCHMARK_WITHIN_80_PERCENT' if value<=.8*limit else 'OBSERVED_BENCHMARK_OVER_80_PERCENT'
 record={'memory_available_proc_meminfo':available,'cgroup_memory_raw':cgroup,'storage_total_bytes':usage.total,'storage_free_bytes':usage.free,'benchmark_output_bytes_before_resource_and_inventory':size,'benchmark_wall_seconds':benchmark_wall_seconds,'max_worker_peak_rss_bytes':rss,'provider_time_limit_seconds':limits['time'],'provider_output_quota_bytes':limits['output'],'provider_memory_limit_bytes':limits['memory'],'observed_benchmark_reserve_checks':{k:reserve_check(k) for k in limits},'interpretation':'Null means unknown. Reserve checks compare benchmark observations only and are not FINAL capacity approval. Cgroup and provider limits differ. Size excludes this record and inventory.'}
 (root/'resource_diagnostics.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');return record
