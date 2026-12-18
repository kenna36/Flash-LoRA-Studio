"""Verify the dataset flow in a temporary directory, without launching a GPU job."""
import tempfile,io,wave,os
from pathlib import Path
from fastapi import UploadFile,HTTPException
import server as s
with tempfile.TemporaryDirectory(dir=s.R/'logs') as tmp:
    s.D=Path(tmp)/'lib';s.J=Path(tmp)/'runs';s.J.mkdir();s.D.mkdir()
    s.create('Demo')
    b=io.BytesIO()
    with wave.open(b,'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(8000);f.writeframes(bytes(11*8000*2))
    b.seek(0)
    a=UploadFile(b,filename='Þór.wav')
    t=UploadFile(io.BytesIO('caption: test\nbpm: 120\nlyrics:\nVölva'.encode()),filename='Þór.txt')
    assert s.upload('Demo',[a,t])['added']==1
    r=s.tracks('Demo')[0]
    assert r['lyrics']=='Völva' and r['bpm']==120
    s.edit('Demo',0,s.Edit(caption='test',lyrics='Example',role='train'))
    assert s.music('Demo',0).exists()
    s.create('Second','Demo')
    assert s.tracks('Second')[0]['lyrics']=='Example'
    try:s.create('../invalid');raise RuntimeError('invalid name')
    except HTTPException:pass
    d=s.Train(dataset='Demo',name='Test',trigger='Demo',epochs=1,rank=8,alpha=8,dropout=.05,lr=.0001,accum=1,seed=1,limit=2048,patience=1,refit=False)
    s.start=lambda *args:args
    s.active=lambda:dict(action='Training')
    s.Q=Path(tmp)/'queue.json'
    assert s.train(d)['queued']==['Test']
    assert s.queue_state()['pending'][0]['name']=='Test'
    # Aligned audio and text must be partitioned together and stay in the same split.
    import hashlib,numpy as np,soundfile as sf
    sample=Path(tmp)/'long.wav'
    signal=np.linspace(-.8,.8,8000*48,dtype=np.float32)
    sf.write(sample,signal,8000,subtype='FLOAT')
    words=[str(i)+' '+('blue water '*47).strip() for i in range(12)]
    lyric='[Verse]\n'+'\n'.join(words)
    track=dict(r,name='Long',lyrics=lyric,duration=48,path=str(sample),role='train',
               sha256=hashlib.sha256(sample.read_bytes()).hexdigest())
    s.create('Long')
    s.save(s.library('Long'),[track])
    plan=d.model_copy(update=dict(dataset='Long',name='Aligned',limit=6144))
    try:s.training_plan(plan);raise AssertionError('Oversized lyrics accepted without alignment')
    except HTTPException as e:assert '4096' in e.detail
    plan.omit_oversize=True
    assert s.training_plan(plan)[0][0][1][0]['lyrics']=='[Vocals] ...'
    plan.omit_oversize=False
    times=[dict(text=t,start=i*4+.5,end=i*4+3.5,approved=True) for i,t in enumerate(words)]
    timeline=s.library('Long').parent/'timeline.json'
    s.save(timeline,[times])
    rows=s.training_plan(plan)[0][0][1]
    assert len(rows)>=2 and all(x['role']=='train' for x in rows)
    assert '\n'.join(x['lyrics'] for x in rows)==lyric
    assert not list(sample.parent.glob('clip-*.wav'))
    clips=s.textfit.materialize(rows,Path(tmp)/'clips')
    assert np.array_equal(np.concatenate([sf.read(x['path'],dtype='float32')[0] for x in clips]),signal)
    assert s.tracks('Long')[0]==track
    times[0]['approved']=False
    s.save(timeline,[times])
    try:s.training_plan(plan);raise AssertionError('Unreviewed timing accepted')
    except HTTPException:pass
    plan.lyrics_mode='omit'
    assert s.training_plan(plan)[0][0][1][0]['lyrics']=='[Vocals] ...'
    assert s.textfit.clean('  A  B  \n\n C  ')=='A B\nC'
    d.name='Sweep'
    d.tokenizer='all'
    d.hq=True
    assert len(s.train(d)['queued'])==3
    for key,suffix in s.SUFFIX.items():
        config=s.read(s.J/('Sweep-'+suffix)/'configs/training.json')
        assert config['tokenizer']==key and config['rank']==64
    assert s.read(s.J/'Test/songs.json')[0]['lyrics']=='Example'
    d.name='Pilot'
    d.tokenizer='flash-audiotok-v1'
    d.v4=True
    d.add_dit=True
    d.score_share=50 if s.training_options()['scores'] else 0
    assert s.train(d)['queued']==['Pilot-DiT','Pilot']
    assert s.read(s.J/'Pilot-DiT/configs/training.json')['rank']==16
    assert s.read(s.J/'Pilot/configs/training.json')['rank']==64
    assert s.read(s.J/'Pilot/configs/training.json')['score_share']==d.score_share
    from unittest.mock import patch
    d.name='EncoderCheck'
    d.target='dit'
    d.dit_encoder='ms2'
    flags=s.components.ready()
    song=s.Render(caption='Folk',lyrics='Example',duration=30,scale=1,seed=1,sampler='midpoint',
                  steps=24,cfg_scale=2,temperature=1,top_k=50,top_p=.9,penalty=1,window=50,abc=False)
    assert song.lm_base=='flash'
    for key in s.components.king.PINS:
        song.lm_base=key
        for installed,reason in [(False,'Settings'),(True,'ABC')]:
            song.abc=installed
            with patch.object(s,'active',return_value=False),patch.object(s.components,'ready',return_value={key:installed}):
                try:s.render(song);raise RuntimeError('Invalid King request accepted')
                except HTTPException as e:assert reason in e.detail
    with patch.object(s.components,'ready',return_value=dict(flags,ms2=False)):
        try:s.training_plan(d);raise RuntimeError('MS2 allowed before install')
        except HTTPException as e:assert 'MS2' in e.detail
    with patch.object(s.components,'ready',return_value=dict(flags,ms2=True)):
        assert s.training_plan(d)[0][0][0]['dit_encoder']=='ms2'
    d.dit_encoder='luni'
    with patch.object(s.components,'ready',return_value=dict(flags,luni=False)):
        try:s.training_plan(d);raise RuntimeError('Luni allowed before install')
        except HTTPException as e:assert 'Luni' in e.detail
    with patch.object(s.components,'ready',return_value=dict(flags,luni=True,lvw=True)),patch.object(s,'active',return_value=False):
        assert s.training_plan(d)[0][0][0]['dit_encoder']=='luni'
        song.lm_base='flash'
        song.dit='@lvw'
        try:s.render(song);raise RuntimeError('Wrong LvW sampler accepted')
        except HTTPException as e:assert 'Euler' in e.detail
    d.dit_encoder='acespec'
    clip=Path(tmp)/'music.wav'
    clip.touch()
    with patch.object(s,'files',return_value={'clip':clip}),patch.object(s.components,'ready',return_value=dict(flags,hissyfilter=True)):
        assert not song.save_mp3 and not song.song_title
        s.save(clip.with_name('settings.json'),dict(options=dict(seed=42)))
        s.rename_song(s.RenameSong(id='clip',song_title='  Lake / River  '))
        assert s.audio_name(clip)=='Lake _ River'
        assert s.read(clip.with_name('settings.json'))['options']['seed']==42
        clip.with_suffix('.mp3').touch()
        assert s.mp3_file('clip').filename=='Lake _ River.mp3'
        clip.with_name('hissy-1.0.mp3').touch()
        assert s.mp3_file('clip',1.).filename=='Lake _ River - Hissyfilter 1.0.mp3'
        clip.with_name('luni.mp3').touch()
        assert s.mp3_file('clip','luni').filename=='Lake _ River - Luni.mp3'
        for key,level in [('clip',1.5),('../unknown',0)]:
            try:s.mp3_file(key,level);raise RuntimeError('Invalid MP3 download')
            except HTTPException:pass
        for path,level in [('clip',2.0),('../unknown',1.0)]:
            try:s.filter_song(path,level);raise RuntimeError('Invalid filter request')
            except HTTPException:pass
        assert s.filter_song('clip',.5)==('Filtering','0.5',str(clip))
        clip.with_name('hissy-0.5.wav').touch()
        assert s.filtered(clip)==[.5]
        try:s.filter_song('clip',.5);raise RuntimeError('Overwrite allowed')
        except HTTPException:pass
    with patch.object(s,'R',Path(tmp)):
        (Path(tmp)/'logs').mkdir(exist_ok=True)
        s.set_hold(True)
        song.dit=''
        song.song_title='Preview'
        first=s.render(song)['request']
        song.song_title='Second'
        second=s.render(song)['request']
        s.queue_song(second,'up')
        assert s.queue_state()['pending'][-2]['request']==second
        s.queue_song(first,'remove')
        s.queue_song(second,'remove')
        assert s.queue_state()['hold']
        pending=s.queue_state()['pending']
        broken=song.model_copy(update={'lyrics':' '})
        try:s.render_parts([song,broken]);raise RuntimeError('Invalid split accepted')
        except HTTPException:pass
        assert s.queue_state()['pending']==pending
        batch=s.render_parts([song,song.model_copy(update={'song_title':'Part two'})])
        assert batch['queued']==['Second','Part two']
        for part in s.queue_state()['pending'][-2:]:s.queue_song(part['request'],'remove')
        s.set_hold(False)
    d.name='Isolated'
    d.target='dit'
    d.add_dit=False
    d.tokenizers=['flash-audiotok-v1']
    assert s.train(d)['queued']==['Isolated-DiT']
    assert not (s.J/'Isolated').exists()
    d.name='Pair'
    d.dit_merge=False
    d.target='both'
    d.tokenizers=list(s.SUFFIX)[:2]
    assert len(s.train(d)['queued'])==4
print('Dataset, edit, copy, validation, concurrency and snapshot tests passed')
