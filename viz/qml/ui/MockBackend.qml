import QtQuick

// A stand-in for the Python `backend` (viz/qml/backend.py) so these files open and render in Qt Design Studio or Qt Creator's QML preview, where
// there is no Python. It has the same properties the pages read and does nothing when they call it. Edit the values to see other states
// (for example canRun: false, missing, error). It is never used when the app runs: Main.qml prefers `pythonBackend`.
// Tables are left empty: they are Python models (`viz/qml/models.py`), and a design-time table would need its own QML model.
QtObject {
    property var state: ({
        source: "factory", marginal: "typical", upAxis: "z", alignment: "auto", scopeIndex: 0, stlScale: 0, nestsUnit: "m",
        trackerIndex: -1, ruleIndex: 0, floorUm: 0, useBuilds: false, nBuilds: 5, requireAll: false, elevationIndex: 0,
        roleIndex: -1, name: "", logNames: false, demo: false,
        cpEnabled: false, cpTarget: 0, cpObjectives: ["A0", "A1", "TUR", "risk"], cpMaxiter: 60, cpPopsize: 15, cpSeed: 0,
        isFactory: true, hasQif: false, hasNests: false, sceneReady: false, hasRun: false, isQifScene: false, nPlans: 0,
        missing: ["build a scene", "choose the instrument model", "choose your role", "add a plan"],
        canRun: false, canBuild: true, canExplain: false
    })
    property var texts: ({
        qifLabel: "", stlLabel: "", nestsLabel: "(the rule-drawn placeholder network)",
        sceneSummary: "built-in factory cell (synthetic): 6 characteristics, 54 targets (20 datum targets)",
        sceneWarning: "", sceneNotes: "- (scene notes appear here)",
        provenance: "<b>Instrument model:</b> (shown here once a review has run)",
        warnings: "PLACEHOLDER process statistics are in use: the risk figures are illustrative only.",
        explain: "", signoffStatus: "", cpWarning: "",
        logMessage: "Every review is logged to <log directory>/review_log.jsonl (this machine only; no telemetry)."
    })
    property var lists: ({ scopes: [], plans: ["#1 synthetic: 4 evenly spaced at 1.25 m: 4 stations, cell frame, by synthetic"],
                           explainPlans: ["#1 synthetic: 4 evenly spaced at 1.25 m"], explainChars: ["(the one with the most risk)"],
                           signoffChoices: ["None of these is acceptable", "#1 synthetic: 4 evenly spaced at 1.25 m"] })
    readonly property var constants: ({
        trackerLabels: ["Sensor noise only (the step-1 instrument)", "Sensor noise + NPL geometric parameters (Hughes 2011 residual), consider mode"],
        ruleLabels: ["simple acceptance", "conformance probability (slow)"], elevationLabels: ["none", "API T3: -60 to +77 deg"],
        marginalLabels: ["typical: mean +10 um, std 10 um", "stress case: mean +38 um, std 3 um"], marginalKeys: ["typical", "stress"],
        roles: ["engineer", "metrologist", "planner", "researcher", "other"], objectives: ["A0", "A1", "TUR", "risk"], logFileName: "review_log.jsonl"
    })
    property bool busy: false
    property real progress: 0.4
    property string status: "To run: build a scene, choose the instrument model, choose your role, add a plan."
    property string error: ""
    property int figureRevision: 0
    property var comparisonModel: null
    property var characteristicsModel: null
    property var plannedModel: null
    property var skippedModel: null

    function setValue(key, value) { }
    function setObjective(name, checked) { }
    function loadQif(url) { }
    function loadStl(url) { }
    function loadNests(url) { }
    function clearNests() { }
    function buildScene() { }
    function applyClusterEdits() { }
    function addPlanFiles(urls) { }
    function removePlan(index) { }
    function runReview() { }
    function selectExplainPlan(index) { }
    function explain(planIndex, charIndex, trials) { }
    function signOff(choiceIndex, reason) { }
    function exportJson(url) { }
    function exportFigure(which, url) { }
    function clearError() { }
}
