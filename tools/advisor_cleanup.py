"""Delete an owned CLI conversation through its documented /resume picker.

Exact ID filtering and the visible confirmation are required. No database edits,
global purge or deleting conversations merely by their position in the list.
"""
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import time
import uuid
from advisor_vision import advisor_model


def delete_owned(root, agy, conversation_id):
    try:
        if str(uuid.UUID(conversation_id))!=conversation_id:return False
        owned=[json.loads(line) for line in (root/'owned-sessions.jsonl').read_text().splitlines()]
        if conversation_id not in {r['id'] for r in owned}:return False
        master,slave=pty.openpty()
        fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack('HHHH',40,180,0,0))
        proc=subprocess.Popen([agy,'--model',advisor_model(),'--mode','plan',
            '--settings',str(root/'settings.json'),'--disable-slash-commands'],
            cwd=root,stdin=slave,stdout=slave,stderr=slave,start_new_session=True,
            env={**os.environ,'TERM':'xterm-256color'})
        os.close(slave)
        def wait_for(needle,seconds=12):
            buf='';deadline=time.monotonic()+seconds
            while time.monotonic()<deadline:
                if select.select([master],[],[],.2)[0]:
                    try:buf+=os.read(master,16384).decode(errors='replace')
                    except OSError:return False
                    if 'Do you trust the contents of this project?' in buf:
                        # Only our empty per-user runtime directory, with deny policy.
                        os.write(master,b'\r');buf=''
                    clean=re.sub(r'\x1b\[[0-9;?<>]*[A-Za-z]','',buf)
                    if needle in clean:return True
            return False
        try:
            if not wait_for('? for shortcuts'):return False
            os.write(master,b'/resume\r')
            # The heading appears before the picker accepts input. Waiting for
            # its search prompt prevents dropping the first UUID characters.
            if not wait_for('Type to search conversations'):return False
            os.write(master,b'\x1b[200~'+conversation_id.encode()+b'\x1b[201~')
            if not wait_for('└ '+conversation_id):return False
            os.write(master,b'\x1bOS')
            if not wait_for('Delete? (y/n)'):return False
            os.write(master,b'y')
            return wait_for('No matching conversations.')
        finally:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=2)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            os.close(master)
    except (OSError,ValueError,KeyError):return False


def cleanup_pending(root,agy):
    ledger=root/'owned-sessions.jsonl'
    if not ledger.exists():return
    records=[json.loads(line) for line in ledger.read_text().splitlines()]
    done={r['id'] for r in records if r.get('cleanup')=='deleted'}
    for cid in dict.fromkeys(r['id'] for r in records if r['id'] not in done):
        ok=delete_owned(root,agy,cid)
        with ledger.open('a') as out:out.write(json.dumps({'id':cid,'time':time.time(),'cleanup':'deleted' if ok else 'pending'})+'\n')
