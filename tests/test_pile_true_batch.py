from types import SimpleNamespace
import pytest
import torch
from so101.control_model.pile_training_loader import TrainingLoader
from so101.train_entity_sim import resume_training_log


def test_eight_drawn_then_one_cursor_commit():
    obj=TrainingLoader.__new__(TrainingLoader);obj.cursor=5;obj.queue=SimpleNamespace(cursor=5)
    def get():
        i=obj.queue.cursor;obj.queue.cursor+=1
        return {'images':torch.zeros(1,3,240,320),'actions':torch.zeros(50,6)}, {'tick':100+i}, {'samples':1,'label_calls':51,'recording_ids':[str(i)]},{'ordinal':i}
    obj.get=get;batch,_,counts,_,info,_=obj.get_batch(8)
    assert list(batch['images'].shape)==[8,1,3,240,320] and counts['label_calls']==408 and counts['recording_ids']==list(map(str,range(5,13)))
    assert obj.cursor==5 and [x['ordinal'] for x in info]==list(range(5,13));assert obj.committed(8)==13
    with pytest.raises(AssertionError):obj.committed(8)


def test_batch_resume_keeps_schedule_identity_and_rejects_bad_cursor():
    cfg={'validation_interval':5,'batch_size':1,'micro_batch_size':2,'pile_sampler':{'mode':'parallel','seed':61000}};req={**cfg,'batch_size':8,'micro_batch_size':8}
    for cursor in [4,5]:
        saved={'run_config':cfg.copy(),'steps':[{'batch_size':1}]*5,'pile_consumed_cursor':cursor}
        if cursor==4:
            with pytest.raises(ValueError):resume_training_log(saved,req,5)
        else:
            result=resume_training_log(saved,req,5);assert result['run_config']['batch_size']==8 and result['pile_consumed_cursor']==5 and result['steps'][-1]['batch_size']==1
