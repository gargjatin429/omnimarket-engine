// Tabular Editor 2 C# Automation Script 02: Standardize Calculation Group Precedence & Folder Hygiene
// Run via: TabularEditor.exe <model.bim> -S bi/scripts/02_create_calc_groups_and_format.csx

int nextPrecedence = 10;
foreach (var cg in Model.CalculationGroups)
{
    cg.CalculationGroupPrecedence = nextPrecedence;
    nextPrecedence += 10;
}

// Ensure dedicated _Measures table holds explicit display folders for Epistemic Hygiene
if (Model.Tables.Contains("_Measures"))
{
    var mt = Model.Tables["_Measures"];
    foreach (var col in mt.Columns)
    {
        col.IsHidden = true;
    }
    foreach (var m in mt.Measures)
    {
        if (string.IsNullOrWhiteSpace(m.DisplayFolder))
        {
            if (m.DataCategory == "ImageUrl")
                m.DisplayFolder = "04_Inline_SVG_MicroVisuals";
            else if (m.Description.Contains("[Calibrated Simulation]"))
                m.DisplayFolder = "03_Calibrated_Simulation_WhatIf";
            else if (m.Description.Contains("[Causal Estimate]"))
                m.DisplayFolder = "02_Causal_Estimates";
            else
                m.DisplayFolder = "01_Empirical_Facts";
        }
    }
}
