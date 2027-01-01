from dataclasses import replace

def hold(plan,slot,cap,quote):
    return quote(slot.model,slot.in_cap,cap,n_votes=len(slot.gate_angles)*2,
                 vote_model=plan.vote_model,vote_in_cap=plan.vote_in_cap,
                 vote_out_cap=plan.vote_out_cap,renders=4)

def fits(plan,ledger,slot,cap,quote):
    q=hold(plan,slot,cap,quote)
    return ledger.can_admit(q.nominal,q.calls,renders=q.renders,guarded=q.guarded,exclude_slot=slot.name)

def room(plan,ledger,slot,quote,ceiling):
    if type(ceiling)!=int or ceiling<slot.out_cap:raise ValueError('ceiling')
    low=slot.out_cap;high=ceiling
    if not fits(plan,ledger,slot,low,quote):return None
    while low<high:
        mid=(low+high+1)//2
        if fits(plan,ledger,slot,mid,quote):low=mid
        else:high=mid-1
    return low

def for_final(plan,ledger,slot,previous_outcome,quote,*,last_edit):
    if (not last_edit or slot.name!='U2'or slot.mandatory or previous_outcome!='incomplete_call'
        or not plan.optional_edits or slot!=plan.optional_edits[-1] or slot.name in ledger.holds
        or slot.out_cap>=16000):
        return slot
    cap=room(plan,ledger,slot,quote,16000)
    if cap is None or cap<=slot.out_cap:return slot

    return replace(slot,out_cap=cap)
