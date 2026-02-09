export interface ParamDef {
  path: string;
  type: "float" | "int" | "bool" | "choice";
  default: number | boolean | string;
  label: string;
  min?: number;
  max?: number;
  step?: number;
  choices?: string[];
  unit?: string;
}
