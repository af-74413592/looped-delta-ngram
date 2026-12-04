"""Read archived envelopes without exposing archived names in the model API."""
from copy import deepcopy


def adapt_payload(payload, *, schema, content_hash, payload_hash):
    if not isinstance(payload, dict) or payload.get('schema') != 'bucket_delta.checkpoint.v5':
        return payload
    if (payload.get('content_sha256') != payload_hash(payload)
            or payload.get('config_sha256') != content_hash(payload['config'])
            or payload.get('contract_sha256') != content_hash(payload['contract'])):
        raise ValueError('archived checkpoint integrity check failed')
    result = deepcopy(payload)
    result['schema'] = schema
    result['config'] = adapt_memory_config(result['config'])
    result['config_sha256'] = content_hash(result['config'])
    result['content_sha256'] = payload_hash(result)
    return result


def adapt_memory_config(config):
    config = dict(config)
    if config.get('value_path') == 'v75_factored':
        config['value_path'] = 'homogeneous_factored'
    return config


def adapt_run_config(config):
    config = deepcopy(config)
    if config.get('schema') == 'bucket_delta_run_v1':
        config['schema'] = 'bucket_delta_run'
    if 'memory' in config:
        config['memory'] = adapt_memory_config(config['memory'])
    return config


def accepts_pool_schema(schema):
    return schema in ('bucket_delta_pool', 'bucket_delta_pool_v1', 'v6_bidirectional_excess_calibration_v1')


def is_toy_pool_schema(schema):
    return schema in ('bucket_delta_pool', 'bucket_delta_pool_v1')


def accepts_index_schema(schema):
    return schema in ('bucket_delta_jsonl_index', 'bucket_delta_jsonl_index_v1')


def is_dictionary_frequency(schema):
    return schema in ('bucket_delta_dictionary_frequency', 'bucket_delta_dictionary_frequency_v1')
