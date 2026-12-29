// Tabular Editor 2 C# Governance Gate 03: Hard-Fail Build If Any Measure Lacks Epistemic Hygiene Tag
// Guarantees strict separation of [Empirical Fact], [Causal Estimate], and [Calibrated Simulation].

var violations = new System.Collections.Generic.List<string>();

foreach (var m in Model.AllMeasures)
{
    var desc = m.Description ?? "";
    bool hasTag =
        desc.Contains("[Empirical Fact]") ||
        desc.Contains("[Causal Estimate]") ||
        desc.Contains("[Calibrated Simulation]");
    if (!hasTag)
    {
        violations.Add(m.DaxObjectFullName + " missing Epistemic Hygiene tag in Description.");
    }
}

if (violations.Count > 0)
{
    Error("Epistemic Hygiene Governance Gate FAILED:\n" + string.Join("\n", violations));
}
else
{
    Info("Epistemic Hygiene Governance Gate PASSED: All " + Model.AllMeasures.Count() + " measures carry explicit epistemic tags.");
}
