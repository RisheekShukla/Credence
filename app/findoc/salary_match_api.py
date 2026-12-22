"""POST /financial/salary-credit-match (Phase 16). Stateless, deterministic, no provider call,
no PDF reading: the caller submits the two extraction results it already holds. Named
"match", not "verification", because the inputs are caller-submitted (see
app/findoc/salary_match.py)."""

from __future__ import annotations

from fastapi import APIRouter

from app.findoc import salary_match as sm
from app.findoc.salary_match_schemas import (
    AmountOnlyCreditModel,
    CandidateModel,
    IdentityModel,
    ProvenanceModel,
    SalaryCreditMatchRequest,
    SalaryCreditMatchResponse,
    SlipFactsModel,
    StatementFactsModel,
    SubmissionCheckModel,
    UnreadableRowModel,
    WindowCoverageModel,
    WindowModel,
)

router = APIRouter(prefix="/financial", tags=["financial"])


def _money(value) -> str | None:
    return None if value is None else f"{value:.2f}"


def _candidate(c: sm.Candidate) -> CandidateModel:
    return CandidateModel(transaction=c.index, date=c.date.isoformat(), description=c.description, credit=_money(c.credit), balance=_money(c.balance),
                          lines=c.lines, amount_kind=c.amount_kind, employer_evidence=c.employer_evidence, salary_keyword=c.salary_keyword,
                          period_label=c.period_label, balance_continuity=c.balance_continuity, balance_continuity_detail=c.balance_continuity_detail,
                          rank=list(c.rank), discrepancies=c.discrepancies)


def to_response(r: sm.MatchResult) -> SalaryCreditMatchResponse:
    w, cov, s, st = r.window, r.coverage, r.slip, r.statement
    return SalaryCreditMatchResponse(
        outcome=r.outcome, reasons=r.reasons,
        provenance=ProvenanceModel(salary_slip="caller_submitted", bank_statement="caller_submitted", independently_verified=False, note=sm.PROVENANCE_NOTE),
        window=WindowModel(anchor=w.anchor.isoformat(), start=w.start.isoformat(), end=w.end.isoformat(), days_before=w.days_before, days_after=w.days_after) if w else None,
        window_coverage=WindowCoverageModel(status=cov.status, reasons=cov.reasons,
                                            statement_start=cov.statement_start.isoformat() if cov.statement_start else None,
                                            statement_end=cov.statement_end.isoformat() if cov.statement_end else None, period_source=cov.period_source,
                                            unreadable_in_window=[UnreadableRowModel(**vars(u)) for u in cov.unreadable_in_window]) if cov else None,
        salary_slip=SlipFactsModel(employee_name=s.employee_name, employer_name=s.employer_name, pay_period=s.pay_period,
                                   net_salary=_money(s.net), gross_salary=_money(s.gross), currency=s.currency),
        statement=StatementFactsModel(account_holder=st.account_holder, period_start=st.period[0].isoformat() if st.period else None,
                                      period_end=st.period[1].isoformat() if st.period else None, currency=st.currency, status=st.status, completeness=st.completeness),
        identity=IdentityModel(verified=False, name_comparison=r.identity.name_comparison, employee_name=r.identity.employee_name,
                               account_holder=r.identity.account_holder, note=sm.IDENTITY_NOTE),
        match=_candidate(r.match) if r.match else None, candidates=[_candidate(c) for c in r.candidates],
        amount_only_credits=[AmountOnlyCreditModel(transaction=a.index, date=a.date.isoformat(), description=a.description, credit=_money(a.credit), amount_kind=a.amount_kind)
                             for a in r.amount_only],
        submission_checks=[SubmissionCheckModel(**vars(c)) for c in r.submission_checks], reviewer_flags=r.reviewer_flags, note=sm.DECISION_NOTE)


@router.post("/salary-credit-match", response_model=SalaryCreditMatchResponse,
             summary="Match a salary slip's pay to a bank-statement credit (deterministic; caller-submitted extraction results).")
def salary_credit_match(body: SalaryCreditMatchRequest) -> SalaryCreditMatchResponse:
    return to_response(sm.match(body.salary_slip, body.bank_statement, body.days_before, body.days_after))
