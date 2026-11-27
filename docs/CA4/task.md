# CA4 task — Project work, part 4: Machine Learning

Source: Canvas assignment 59234, course 14185 (IND320-1 26H Data to decision).
Captured 2026-11-26 from the rendered page (MHTML save), converted to Markdown.

| Field | Value |
|---|---|
| Deadline | Fri 2026-11-27 23:59 |
| Available from | Fri 2026-11-13 12:00 |
| Attempts | unlimited |
| Status at capture | not graded, in progress |
| Submission | one file (PDF/HTML); screencast by link or in the repo |

The text below is verbatim. Inline links were flattened to plain words by the
conversion; lists are preserved as the page rendered them. Nothing here has been
paraphrased — read this before `STATUS.md` or `DECISIONS.md`, which describe what
was built against it.

## General (same as in part 3)

- If you push new updates to the main branch of your GitHub repository before the
  peer review and teacher feedback, things will get cluttered.
- Create and use a new branch in the GitHub repository for new updates.
- When peer review 3 and feedback 3 are finished, merge your changes into the
  main branch (see figure in Padlet).
- All project work in IND320 will result in personal hand-ins and online apps.
- A Jupyter Notebook run locally on your computer.
- This will be your basic development and documentation platform.
- Must include a brief description of AI usage.
- Must include a 300-500-word log describing the compulsory work (including both
  Jupyter Notebook and Streamlit experience).
- Must include links to your public GitHub repository and Streamlit app (see
  below) for the compulsory work.
- Document headings should be clear and usable for navigation during development.
- All code blocks must include enough comments to be understandable and
  reproducible if someone inherits your project.
- All code blocks must be run before an export to PDF so the messages and plots
  are shown. In addition, add the .ipynb file to the GitHub repository where you
  have your Streamlit project.
- A Streamlit app running at https://[yourproject].streamlit.app/.
- This is an online version of the project, accessing data that has been uploaded
  to your MongoDB database and data directly downloaded from Magasinstatistikk's
  API, open-meteo.com's API and the Norwegian Bank's API.
- The code, hosted on GitHub, must include relevant comments from the Jupyter
  Notebook and further comments regarding Streamlit usage.
- There are four parts in the project work, building on each other and resulting
  in a final portfolio and app to be presented at the end of the semester.
- Co-operation is applauded, and the use of AI tools is encouraged.

## Tasks

(new from here)

### Accounts and repositories

- Reuse your account, repository and Streamlit app from the previous part of the
  project work.
- Until peer review and feedback have been completed, push to a temporary GitHub
  branch for later merging.

### Jupyter Notebook

- Make a function for downloading Euro and USD currency exchange rates from the
  Norwegian Bank (NB) currency API and show that it works.
- Investigate possible timezone differences between Magasinstatistikk, ENTSO-E,
  OpenMeteo and NB and report your findings, plus solutions if needed.
- Using the River framework, make a function for SARIMAX or a lag-based Machine
  Learning with predictions of the coming months' fillings for a single region
  (according to Magasinstatistikk), letting relevant model parameters, length of
  history and horizon, and selection of data sources be inputs to the function.
- Choose a reasonable time resolution for your input data so the function doesn't
  use an unreasonable amount of time while still performing well. Include
  findings in the report.
- Test the function for various settings, report your findings (how you tested
  and your experiences) and let the best solution be the default setting when
  used in Streamlit.
- Include the sketch mentioned in "Streamlit app, refactoring -> Structure and
  navigation" below.
- Remember to fill in the log and AI mentioned in the General section above.

### Streamlit app, refactoring

#### Theme

- If you haven't already, choose colours, graphical elements, etc. that you find
  pleasing and consistent.

#### Plotting

- Exchange all static plots (matplotlib/seaborn) with dynamic plots (Plotly,
  Streamlit, Bokeh, ...).
- Theme your plots to match the overall app theme.

#### Structure and navigation

- Find a way of ordering the pages that makes logical sense, e.g., based on the
  type of tasks (exploratory, anomalies, predictive), the source of the data
  (Magasinstatistikk, electricity, weather, currency), or similar.
- Before deciding on the structure, check which new elements are to be included
  below. Use pen and paper, PowerPoint, or another tool to organise your content
  before changing your code. Include the sketch in your Jupyter Notebook.
- Let the menu bar reflect these changes, possibly including grouping, headers,
  or similar. You can, for instance, have one common front page pointing to two
  or three main analysis pages, which have their own menus pointing to single
  pages. If you group pages like this, consider colour themes or other effects to
  emphasise which group is active.
- Regarding user-friendliness, for some pages it is natural to rely on selection
  on a main page; for other pages, local selections make more sense (e.g., year,
  location, ...). Use the session state to propagate selections across pages.
- Should we let the LineChartColumn page go -- or maybe join it with other data
  overview stuff?

### Streamlit app, new elements and updates

#### Map and selectors

- Interactive map with GeoJSON-based overlay of any of the three types of areas
  from Magasinstatistikk.
- Convert your previous shapefiles to GeoJSON.
- Show outlines of the areas.
- Add a selector that enables colouring by Price area, Water area, or Weather
  property (aggregated over a relevant period).
- Colour the areas (transparently) using the relevant value according to the
  chosen time (use an interactive st element to choose time).
- Let any click in an area lead to a change in the outline of the area (e.g.,
  thicker, contrast colour), and store the selection for other pages.
- Update the SATV plots with weather property selection, and let temperature be
  the default.
- Update the LOF with weather property selection.

#### Meteorology and Magasinstatistikk

- Transform our Sliding Window Correlation with selectable lag and window length
  into a Streamlit equivalent with Plotly graphics (or equivalent).
- Include a selector for meteorological properties and correlate against a
  representative variable from the Magasinstatistikk.
- After implementation, play with the controls and check if you can spot any
  changes in correlations that can be interesting for predictions. Report your
  findings in the Jupyter Notebook log.

#### Forecasting of water magazine filling

- Create an interface for SARIMAX/Machine Learning where all the relevant
  parameters and exogenous variables are selectable.
- Let the user choose the timeframe for the training data and the forecast
  horizon (let this be synced with the map time frame).
- Forecast water magazine filling with dynamic forecasting, including any
  exogenous variables that are selected.
- Plot the results using Plotly animation.
- See Bonus exercises regarding confidence intervals.

### Streamlit app, bonus content

Select **at least one** task from this list. Report in the log which one you
chose.

#### Waiting time

- Use progress bars, spinners, or similar to indicate work in progress.
- Cache everything that is possible to cache.

#### Error handling

- Try to incorporate checks in the app that handle missing data connections (API
  and database) and NaN/missing values in the data.
- Catch the errors and give useful feedback instead of crashing or giving cryptic
  error messages.

#### Elevation

- open-meteo also has an elevation API. This can be used to add elevation
  information to selected points in the main map or to make a separate elevation
  map.

#### Confidence intervals in SARIMAX

- Use loss=optim.losses.Quantile to predict confidence intervals for the
  forecasts.

### Screencast

10-12-minute screencast where you:

- show your own face when talking (e.g., in a corner of the video),
- briefly showcase your interaction with all pages of your running app (2-4
  minutes),
- explain your visual design choices and app organisation, including how
  navigation works and which controllers affect what (1-2 minutes),
- show and explain key Python code related to data storage and transfer,
  including caching choices and user feedback for time-consuming calls (3-5
  minutes),
- highlight other parts of the project that deserve some screen time, e.g.,
  struggles, victories, smart solutions, things you've learned (1-3 minutes).

If you want, you can combine points above, as long as you give emphasis
approximately as the minute indications say.

- Canvas does not permit upload of more than one file in the assignment.
- If you make a screencast in Panopto, you can share a link to your video and add
  the link to the Jupyter Notebook or as a submission comment (make sure the file
  permissions are open for anyone, as the default is locked and private).
- If you use a different tool for making the screencast, you can upload your video
  to the GitHub repo.

### Evaluation

- The uploaded PDF/HTML, GitHub repository, Streamlit app, and screencast will be
  assessed according to the recipe above.
- By one fellow student in peer review.
- By Liland or Osman.
- TA/Teacher's feedback will be short and instructive regarding points of
  improvement and fulfilment of requirements.
- Final fulfilment of the course will be based on the four rounds of hand-ins
  seen as a whole.
