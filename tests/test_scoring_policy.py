"""Fixed-endpoint reporting preserves all three equal-stratum metrics."""
import pytest

from looped_delta_ngram.common.scoring import VALIDATION_STRATA, policy_contract, summarize_outputs


@pytest.mark.parametrize('full_plan', [True, False])
def test_normalized_primary_metadata_and_ten_stratum_denominators(full_plan):
    rows = []
    for index, stratum in enumerate(VALIDATION_STRATA):
        kind = stratum.split('/')[1]
        for occurrence in range(index + 1):
            rows.append(dict(id=f'{index}/{occurrence}', stratum=stratum,
                reference=dict(kind=kind, answer='Paris'),
                generation=dict(text='Answer: The Paris' if occurrence == 0 else 'Answer: London',
                                completed=True)))
    plan = dict(strata=list(VALIDATION_STRATA),
                items=[dict(id=row['id'], stratum=row['stratum']) for row in rows])
    summary = summarize_outputs(rows, arm='R', plan=plan, full_plan=full_plan)
    for metadata in (policy_contract(), summary):
        assert metadata['primary_metric'] == 'normalized_em_macro'
        assert metadata['checkpoint_policy'] == 'fixed_endpoint'
        assert 'selection_metric' not in metadata and 'selection_eligible' not in metadata
    assert summary['overall_diagnostic']['normalized_em']['rate'] == 10 / 55
    assert len(summary['strata']) == 10
    if full_plan:
        assert summary['normalized_em_macro'] == pytest.approx(sum(1 / n for n in range(1, 11)) / 10)
        assert summary['strict_macro'] == summary['lenient_macro'] == 0
        assert summary['normalized_em_macro'] != summary['overall_diagnostic']['normalized_em']['rate']
    else:
        assert summary['normalized_em_macro'] is summary['strict_macro'] is summary['lenient_macro'] is None
