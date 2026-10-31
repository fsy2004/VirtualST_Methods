"""V044 fresh caller lease using actual ACK and original same-journal transfer."""
import hashlib,json
from pathlib import Path
from work.research_hub_20261016 import d407_minimum_runner_v043b as R
ROOT=R.ROOT
read_json=R.read_json
require=R.require
pin=R.pin
OWNER='01a1942c-6b0d-7571-a01d-3fa877ee1380'

def identity(card, constructed=False):
    state = read_json(ROOT / 'coordination/research_hub_20261016/scientific_loop/state.json')
    require((state['owner'], state['owner_epoch']) == (OWNER, 5), 'stale current root/epoch')
    require((card['owner'], card['epoch']) == (OWNER, 5), 'card root/epoch')
    if constructed:
        return dict(owner=OWNER, epoch=5, constructed_only=True)
    # Actual V044 predecessor receipt preserves the original tool response.
    # Frozen V042 validators expected a later normalized ACK schema, so validate
    # this NEW certificate directly; never rewrite the journal-pinned original.
    engine_relative = 'tools/research_hub_20261016/scientific_loop_graph.py'
    engine_pins = [r for r in card['source_pins'] if r['path'] == engine_relative]
    require(len(engine_pins) == 1, 'pinned canonical graph engine required')
    engine_path = pin(engine_pins[0])
    cert = read_json(pin(card['execution_identity']))
    receipt_path = pin(cert['transfer_receipt'])
    receipt = read_json(receipt_path)
    require(receipt_path == ROOT / 'manifests/d406_graph_owner_transfer_v043_v044.json', 'original V043-to-V044 receipt only')
    require((cert['owner'], cert['epoch']) == (OWNER, 5), 'certificate root/epoch')
    require(receipt.get('schema') == 'd406.scientific_graph.owner_transfer.v1'
            and (receipt['new_actual_owner'], receipt['new_epoch']) == (OWNER, 5)
            and receipt['old_actual_owner'] == '01a192cf-2fe8-7b32-b0df-0bfe778c0c84'
            and receipt['old_epoch'] == 4, 'original transfer ancestry')
    require(all(receipt.get(k) is True for k in ('verified_single_successor', 'successor_verified_ready',
            'final_ack_dispatched', 'predecessor_allstop_after_event')), 'actual transfer/ACK flags')
    graph_directory = ROOT / 'coordination/research_hub_20261016/scientific_loop'
    require(Path(receipt['graph_directory']).resolve() == graph_directory.resolve(), 'same actual graph required')
    ack = receipt['actual_final_ack_dispatch_receipt']
    require(ack.get('isError') is False and isinstance(ack.get('content'), list), 'actual FINAL_ACK dispatch tool failure')
    destinations = []
    for item in ack['content']:
        if item.get('type') == 'text':
            value = json.loads(item['text'])
            if isinstance(value, dict) and 'threadId' in value:
                destinations.append(value['threadId'])
    require(destinations and all(v == OWNER for v in destinations), 'actual FINAL_ACK destination')
    event = cert['owner_transfer_event']
    body = {k:v for k,v in event.items() if k != 'hash'}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'),
                            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    require(event['hash'] == digest and event['event']['op'] == 'OWNER_TRANSFER'
            and event['seq'] == 306 and event['prev_hash'] == receipt['prior_journal_head']
            and event['owner'] == receipt['old_actual_owner'] and event['owner_epoch'] == receipt['old_epoch'], 'actual transfer event digest/chain')
    payload = event['event']['payload']
    require((payload['new_owner'], payload['new_epoch']) == (OWNER, 5), 'actual event destination/epoch')
    event_pin = payload['receipt_pin']
    require(Path(event_pin['path']).resolve() == receipt_path.resolve()
            and event_pin['sha256'] == cert['transfer_receipt']['sha256']
            and event_pin.get('bytes', receipt_path.stat().st_size) == receipt_path.stat().st_size, 'journal original receipt pin')
    from tools.research_hub_20261016 import scientific_loop_graph as engine
    require(Path(engine.__file__).resolve() == engine_path.resolve(), 'canonical graph engine origin')
    replay = engine.ScientificGraph(graph_directory).read()  # read-only deterministic full hash-chain replay
    require((replay['owner'], replay['owner_epoch']) == (OWNER, 5), 'stale journal execution lease')
    require(replay['events'].get(event['event_id']) == engine.digest(event['event']), 'transfer event absent from same journal')
    actual = None
    with (graph_directory / 'events.jsonl').open('rb') as stream:
        for line in stream:
            record = json.loads(line)
            if record['seq'] == 306:
                actual = record
                break
    require(actual == event, 'certificate transfer event differs from original same-journal bytes')
    return dict(owner=OWNER, epoch=5, authority_event_sha256=event['hash'],
                original_receipt_sha256=event_pin['sha256'], actual_ack_destination=destinations[0],
                current_revision=replay['revision'], graph_writes=0)
