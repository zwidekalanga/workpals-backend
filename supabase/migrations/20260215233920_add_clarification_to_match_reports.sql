ALTER TABLE match_reports
  ADD COLUMN IF NOT EXISTS clarification_questions jsonb DEFAULT '[]',
  ADD COLUMN IF NOT EXISTS clarification_answers jsonb DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS pre_clarification_scores jsonb DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS fit_assessment jsonb DEFAULT NULL;
