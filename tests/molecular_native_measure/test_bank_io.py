"""Three small source/unit-bridge fixtures; retain generated files, no acquisition."""
import dataclasses
from pathlib import Path
import unittest
import uuid
import numpy as np
from virtualst import molecular_bank_io as bio


def table():
    values=np.array([[1,3,0],[3,1,0],[2,6,0],[6,2,0],
                     [4,4,0],[8,0,0],[8,8,0],[16,0,0]],float)
    return bio.CountTable(values,tuple(f'cell{i}' for i in range(8)),('g0','g1','zero'),
                          ('a',)*4+('b',)*4,('ctrl','ctrl','stim','stim')*2,
                          ('T',)*8,'constructed-counts','layers/counts')


class BankIOTests(unittest.TestCase):
    def test_control_scale_preserves_response_and_count_units(self):
        counts=table()
        with self.assertRaises(ValueError):
            dataclasses.replace(counts,units='log_normalized')
        with self.assertRaises(ValueError):
            dataclasses.replace(counts,values=counts.values+.25)
        scale=bio.fit_reference_scale(counts,('a','b'),'ctrl',target_total=12.)
        self.assertAlmostEqual(scale.factor,2.)
        changed=counts.values.copy(); changed[np.array(counts.conditions)=='stim']*=10
        scale_changed=bio.fit_reference_scale(dataclasses.replace(counts,values=changed),('a','b'),'ctrl',target_total=12.)
        self.assertEqual(scale_changed.factor,scale.factor)
        reference=bio.build_reference_bank(counts,scale,('a','b'),('T',),('ctrl','stim'))
        self.assertEqual(reference.bank.query_ids,('ctrl','stim'))
        self.assertEqual(reference.bank.basal_query,'ctrl')
        self.assertEqual(reference.bank.state_ids,('a::T','b::T'))
        np.testing.assert_allclose(reference.bank.values[0,:,:2],[[4,4],[12,4]])
        np.testing.assert_allclose(reference.bank.values[1],2*reference.bank.values[0])
        with self.assertRaises(ValueError):
            bio.fit_reference_scale(counts,('missing',),'ctrl',target_total=12.)

    def test_fitted_native_coordinates_hold_boundary_and_operator_equivalence(self):
        counts=table()
        reference=bio.build_reference_bank(counts,bio.fit_reference_scale(counts,('a','b'),'ctrl',target_total=12.),
                                           ('a','b'),('T',),('ctrl','stim'))
        y=np.array([[16,8,0],[32,8,0],[24,8,0],[1000,900,0]],float)
        mask=np.ones_like(y,bool); groups=('F1','F1','F2','H')
        bridge=bio.fit_native_bridge(y,mask,groups,counts.gene_ids,('F1','F2'),reference)
        self.assertEqual(bridge.gene_ids,('g0','g1'))
        np.testing.assert_allclose(bridge.scale,[3.,2.])
        changed=y.copy(); changed[-1,:2]=[2e6,3e6]
        second=bio.fit_native_bridge(changed,mask,groups,counts.gene_ids,('F1','F2'),reference)
        np.testing.assert_array_equal(second.scale,bridge.scale)
        source=np.array([[2.,3.],[5.,1.]])
        native=bridge.to_native_profiles(source)
        np.testing.assert_allclose(bridge.to_source_profiles(native),source)
        linear=np.array([[1.,2.],[.5,1.]])
        np.testing.assert_allclose(native@bridge.transform_linear(linear),
                                   bridge.to_native_profiles(source@linear))
        rescaled_reference=bio.build_reference_bank(counts,bio.fit_reference_scale(counts,('a','b'),'ctrl',target_total=24.),
                                                    ('a','b'),('T',),('ctrl','stim'))
        rescaled_bridge=bio.fit_native_bridge(y,mask,groups,counts.gene_ids,('F1','F2'),rescaled_reference)
        np.testing.assert_allclose(rescaled_bridge.to_native_profiles(2*source),native)

    def test_explicit_mtx_counts_and_annotation_join(self):
        from scipy.io import mmwrite
        from scipy.sparse import coo_matrix
        counts=table()
        work=Path(__file__).resolve().parents[2]/'work/research_hub_20261016/molecular_native_measure/bank_io_fixtures'/uuid.uuid4().hex
        work.mkdir(parents=True,exist_ok=True)
        chosen=np.array([0,1,4,5]); values=counts.values[chosen]
        target=work/'counts.mtx'; mmwrite(target,coo_matrix(values.T))
        genes=work/'genes.tsv'; genes.write_text(''.join(f'{g}\tSYMBOL{i}\n' for i,g in enumerate(counts.gene_ids)))
        barcodes=work/'barcodes.tsv'; barcodes.write_text(''.join(counts.row_ids[i]+'\n' for i in chosen))
        annotation=work/'annotation.tsv'
        annotation.write_text('barcode\tgroup\tstate\tcondition\n'+''.join(
            f'{counts.row_ids[i]}\t{counts.groups[i]}\t{counts.states[i]}\t{counts.conditions[i]}\n' for i in reversed(range(8))))
        options=dict(source_id='constructed-mtx',condition_label='ctrl',barcode_column='barcode',
                     group_column='group',state_column='state',annotation_condition_column='condition')
        loaded=bio.read_10x_mtx(target,genes,barcodes,annotation,**options)
        np.testing.assert_array_equal(loaded.values,values)
        self.assertEqual(loaded.row_ids,tuple('ctrl:'+counts.row_ids[i] for i in chosen))
        self.assertEqual(loaded.gene_ids,counts.gene_ids)
        self.assertEqual(loaded.groups,('a','a','b','b'))
        self.assertEqual(loaded.conditions,('ctrl',)*4)
        normalized=work/'normalized.mtx'; mmwrite(normalized,coo_matrix(np.log1p(values).T))
        with self.assertRaises(ValueError):
            bio.read_10x_mtx(normalized,genes,barcodes,annotation,**options)
        missing=work/'unknown_barcodes.tsv'; missing.write_text('unknown\n'+''.join(counts.row_ids[i]+'\n' for i in chosen[1:]))
        with self.assertRaises((ValueError,KeyError)):
            bio.read_10x_mtx(target,genes,missing,annotation,**options)
        r_annotation=work/'r_rownames.tsv'
        mapping={counts.row_ids[i]: ('renamed_cell0' if i==0 else counts.row_ids[i]) for i in chosen}
        r_annotation.write_text('group\tstate\tcondition\n'+''.join(
            f'{mapping[counts.row_ids[i]]}\t{counts.groups[i]}\tT\tctrl\n' for i in reversed(chosen)))
        r_options=dict(options,annotation_index_is_barcode=True)
        with self.assertRaises(ValueError):
            bio.read_10x_mtx(target,genes,barcodes,r_annotation,**r_options)
        mapped=bio.read_10x_mtx(target,genes,barcodes,r_annotation,barcode_map=mapping,
                               barcode_map_id='constructed-explicit-renaming',**r_options)
        np.testing.assert_array_equal(mapped.values,values)
        self.assertEqual(mapped.row_ids,loaded.row_ids)
        self.assertEqual(mapped.groups,loaded.groups)


if __name__=='__main__': unittest.main()
