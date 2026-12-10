- **`pinneapple_tools.reports.case_study`**: the case study a project is judged by — Problem, Approach, What worked
  and what did not, Outcome — built from the evidence record instead of written by hand (#1458). It reads the same
  `pinneapple.experiment/1` manifest the Lab, the hub and the one-page report read (`CaseStudy.from_folder`), and
  every number in the text is printed with the field it came from (`0.017 [metrics[2].value]`); a sentence that would
  state a number the record does not hold raises `CaseStudyError` at render time rather than shipping a retyped one.
  Text copied out of the record — a description, a check detail — travels as a quoted literal, so its numbers are not
  mistaken for claims. "What didn't" is never empty when a check failed or a round was rejected, and a section the
  record does not fill says so. Writes Markdown, HTML and (with a browser) PDF through the house datasheet.
