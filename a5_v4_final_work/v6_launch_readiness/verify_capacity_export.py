import argparse,hashlib,json,pathlib,stat,zipfile
p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--sidecar',required=True);p.add_argument('--output',required=True);a=p.parse_args();archive=pathlib.Path(a.archive);output=pathlib.Path(a.output)
if output.exists():raise FileExistsError(output)
sha=lambda b:hashlib.sha256(b).hexdigest();digest=sha(archive.read_bytes());side=pathlib.Path(a.sidecar).read_text().split()
if side!=[digest,archive.name]:raise ValueError('sidecar mismatch')
with zipfile.ZipFile(archive) as z:
 names=z.namelist();infos=z.infolist()
 if len(names)!=len(set(names)) or z.testzip() is not None:raise ValueError('invalid ZIP')
 for i in infos:
  n=i.filename
  if n.startswith('/') or '\\' in n or any(s in ('','.','..') for s in n.split('/')) or i.is_dir() or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG):raise ValueError('unsafe member')
  if n.endswith(('.joblib','.npz','.csv')):raise ValueError('sensitive/data artifact forbidden')
 inv=z.read('SHA256SUMS');items=[x.split('  ',1) for x in inv.decode().splitlines()]
 if len(items)!=len({n for _,n in items}) or set(names)!={n for _,n in items}|{'SHA256SUMS'}:raise ValueError('inventory membership')
 for h,n in items:
  if sha(z.read(n))!=h:raise ValueError('inventory mismatch '+n)
 report=json.loads(z.read('validation_capacity/capacity_report.json'));session=json.loads(z.read('validation_session_resources.json'));script=z.read('validation_capacity.py')
 expected='9ed2cd03db6cbe4070e487fd2c53e558c7dab79e0d355371691702703f11b971'
 if sha(script)!=expected or session['probe_sha256']!=expected:raise ValueError('script identity')
 if report['scope']!='VALIDATION_FEATURES_ONLY_SYNTHETIC_LABELS_NO_FIT' or report['validation_count']!=38052 or report['input_identity']['registry_sha256']!='d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb':raise ValueError('scope or identity')
 expected_stages={'identity_model_load','validation_feature_read','all_model_inference','synthetic_label_metrics','serialization_and_synthetic_payload','synthetic_plot_generation','independent_nonbootstrap_checks','archive_export_and_crc_inventory_check'}
 if set(report['stages'])!=expected_stages:raise ValueError('incomplete stages')
 result={'status':'INVENTORY_AND_RECORDED_SCOPE_VERIFIED_PROVIDER_AND_CAPACITY_REVIEW_PENDING','archive_sha256':digest,'inventory_sha256':sha(inv),'inventory_entries':len(items),'script_sha256':expected,'report':report,'session':session,'warning':'Hashes and recorded output do not authenticate provider execution identity or prove a production upper bound.'}
output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'archive_sha256':digest,'inventory_entries':len(items)},indent=2))
