import csv,re
def judge(e,c):
    l=c.lower()
    if c=='(missed)': return ('미검출','')
    phone=any(w in l for w in ['smartphone','iphone','phone'])
    two=bool(re.search(r'two (white )?(smartphones|iphones|apple)',l)) or 'side by side' in l or 'one on the' in l
    if e==1:
        return ('정확','mouse') if 'mouse' in l else ('부분','물체를 device/object로만')
    if e==2:
        if 'mouse' in l and phone and not two: return ('정확','휴대폰·마우스 모두 맞음')
        return ('부분','휴대폰은 맞음, 마우스를 휴대폰으로') if (two or 'mouse' in l) else ('부분','device로만')
    if e==3:
        if ('writ' in l or 'draw' in l) and 'paper' in l:
            if 'phone' in l: return ('부분','쓰기는 맞음, 펜을 휴대폰으로')
            return ('정확','종이에 쓰기/그리기')
        if 'paper' in l and 'wipe' not in l: return ('부분','종이는 맞음, 쓰기 행동 없음')
        return ('오류','쓰기와 무관한 설명')
    if e==4:
        if 'possibly a phone' in l or ('object' in l and not phone): return ('부분','white object로만')
        if ('holding' in l or 'using' in l) and phone: return ('정확','휴대폰을 듦')
        if 'device' in l: return ('부분','device로만')
        return ('오류','휴대폰 조작 아님')
    if e==5:
        if 'holding' in l or any(w in l for w in ['pen to write','pencil to draw','stylus on a table']): return ('오류','사건 전 상태(아직 휴대폰·펜을 든 상태)')
        return ('부분','종이 치운 상태는 맞음, 마우스를 휴대폰으로/누락')
    if e==6:
        if re.search(r'^a white smartphone (is placed|sits)',l): return ('정확','휴대폰만 남음')
        if two: return ('오류','아직 두 물체가 있음(사건 전 상태)')
        return ('부분','손이 남음')
