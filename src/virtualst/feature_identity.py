"""Separate shared image-producer identity from individual case provenance."""
from dataclasses import replace
import json


SCHEMA='virtualst.feature_provenance.v1'


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def bind_feature_producer(image, producer_contract):
    """Bind an explicitly source-frozen producer without discarding case pins.

    The caller verifies producer/receipt metadata; this function does not certify
    an unknown encoder or pretraining overlap. It keeps the original per-case
    feature/selection hashes in the envelope used by inference/fitted artifacts.
    """
    image.validate()
    if (not isinstance(producer_contract,dict) or not producer_contract
            or producer_contract.get('feature_width')!=image.features.shape[1]):
        raise ValueError('explicit producer contract with matching feature_width required')
    producer=json.loads(_json(producer_contract))
    return replace(image,feature_source=_json(dict(schema=SCHEMA,case_id=image.case_id,
        producer_contract=producer,case_provenance=image.feature_source)))


def feature_identity(image):
    """Return one stable identity; plain constructed source strings still work."""
    try:
        envelope=json.loads(image.feature_source)
    except (ValueError,TypeError):
        return image.feature_source
    if not isinstance(envelope,dict) or envelope.get('schema')!=SCHEMA:
        return image.feature_source
    producer=envelope.get('producer_contract')
    if (envelope.get('case_id')!=image.case_id or not isinstance(producer,dict)
            or producer.get('feature_width')!=image.features.shape[1]
            or not isinstance(envelope.get('case_provenance'),str)
            or not envelope['case_provenance']):
        raise ValueError('invalid producer/case provenance envelope')
    return _json(dict(schema='virtualst.feature_producer.v1',producer_contract=producer))
