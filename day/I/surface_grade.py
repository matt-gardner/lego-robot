"""Separate task outcome from the strict force/energy diagnostics; new declarations only."""
def supported_at_rest(ledger,first,last):
    # Full contiguous terminal rest and its latter half: reject a single initial impact.
    # Require net upward table impulse, without a prescribed share of weight or
    # every-tick contact. Report possible mixed support separately; signed impulse
    # alone is never the task verdict (withdrawal, rest and table height still apply).
    rows=[r for r in ledger['rows'] if first<=r['tick']<=last]
    assert rows and [r['tick'] for r in rows]==list(range(first,last+1)) and all(r['phase']=='rest' for r in rows)
    def window(rs):
        table=sum(r['vertical_impulses_Ns'].get('static',0.) for r in rs)
        other=sum(max(v,0.) for r in rs for k,v in r['vertical_impulses_Ns'].items() if k!='static');return dict(table_Ns=table,other_upward_Ns=other,other_upward_exceeds_table=other>table,table_supported=table>0)
    full=window(rows);late=window(rows[len(rows)//2:]);return dict(full=full,latter_half=late,present=bool(full['table_supported'] and late['table_supported']))
