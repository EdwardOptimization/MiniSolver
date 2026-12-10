import sympy as sp
import hashlib
import math
import os
import re

CPP_KEYWORDS = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool",
    "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class",
    "compl", "concept", "const", "consteval", "constexpr", "constinit", "const_cast",
    "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern",
    "false", "float", "for", "friend", "goto", "if", "inline", "int", "long",
    "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr", "operator",
    "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "return", "short", "signed", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "template", "this", "thread_local", "throw",
    "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq"
}

CPP_GENERATED_RESERVED_NAMES = {
    "kp", "dt", "type", "x_in", "u_in", "p_in", "xdot", "jac",
    "current_dt", "scale", "rhs", "d2", "diff", "quad_term", "robust_dist",
    "robust_rhs", "x_next", "k1", "k2", "k3", "k4", "tmp", "res",
    "is_terminal",
}

CPP_GENERATED_RESERVED_PREFIXES = (
    "tmp_", "tmp_d", "tmp_c", "tmp_j", "tmp_jc", "tmp_v", "tmp_l", "tmp_fc", "tmp_fd",
    "lam_", "P_", "A_", "B_", "xp_", "d2_", "rhs_", "scale_", "ms_", "soc_",
)


class DynamicsEquation:
    def __init__(self, mode, state, rhs):
        self.mode = mode
        self.state = state
        self.rhs = rhs


class DynamicsRef:
    def __init__(self, mode, state):
        self.mode = mode
        self.state = state

    def __eq__(self, rhs):
        return DynamicsEquation(self.mode, self.state, rhs)

    def __repr__(self):
        return f"{self.mode}({self.state})"


def Dot(state):
    return DynamicsRef("dot", state)


def Next(state):
    return DynamicsRef("next", state)


class OptimalControlModel:
    def __init__(self, name="Model"):
        self.states = []
        self.controls = []
        self.parameters = []
        self._validate_cpp_identifier("model", name)
        self.name = name
        
        # Dynamics: Dot(state) for continuous ODEs or Next(state) for direct
        # discrete maps. The two modes intentionally cannot be mixed.
        self.dynamics_mode = None
        self.dynamics_rhs = {}
        self.next_state_rhs = {}
        
        # Objective
        self.objective = 0.0
        self.residuals = []
        self.residual_weights = []
        
        # Constraints (g <= 0)
        self.constraints = []
        self.true_constraints = []
        self.constraint_include_terminal = []
        
        # Flags
        self.use_rk4 = True

        # Special Constraints logic
        # Store tuples: (type, data_dict)
        self.special_constraints = []
        
        # Soft Constraints Meta Data
        # list of {index, type='L1'/'L2', weight}. The row/type structure is
        # fixed by Python modeling; generated C++ only refreshes runtime weights.
        self.soft_constraints = []

        self.use_sparse_kernels = True

    def _all_variable_names(self):
        return [s.name for s in self.states] + [u.name for u in self.controls] + [
            p.name for p in self.parameters
        ]

    def _declared_symbols(self):
        return set(self.states) | set(self.controls) | set(self.parameters)

    def _validate_declared_symbols(self, label, *values):
        unknown = []
        declared = self._declared_symbols()
        for value in values:
            if value is None:
                continue
            for expr in self._flatten_expr_list(value):
                unknown.extend(sorted(expr.free_symbols - declared, key=lambda sym: sym.name))
        if unknown:
            names = ", ".join(sym.name for sym in unknown)
            raise ValueError(f"{label} references undeclared symbols: {names}")

    def _validate_cpp_identifier(self, kind, name):
        if not isinstance(name, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            raise ValueError(f"{kind} name {name!r} is not a valid C++ identifier")
        if name in CPP_KEYWORDS:
            raise ValueError(f"{kind} name {name!r} is a reserved C++ keyword")
        if name in CPP_GENERATED_RESERVED_NAMES or any(
            name.startswith(prefix) for prefix in CPP_GENERATED_RESERVED_PREFIXES
        ):
            raise ValueError(f"{kind} name {name!r} is reserved by MiniSolver codegen")
        if name in self._all_variable_names():
            raise ValueError(f"duplicate variable name {name!r}; choose unique state/control/parameter names")

    def state(self, *names):
        symbols = []
        for name in names:
            self._validate_cpp_identifier("state", name)
            s = sp.symbols(name)
            self.states.append(s)
            symbols.append(s)
        if len(symbols) == 1:
            return symbols[0]
        return tuple(symbols)

    def control(self, *names):
        symbols = []
        for name in names:
            self._validate_cpp_identifier("control", name)
            u = sp.symbols(name)
            self.controls.append(u)
            symbols.append(u)
        if len(symbols) == 1:
            return symbols[0]
        return tuple(symbols)

    def parameter(self, *names):
        symbols = []
        for name in names:
            self._validate_cpp_identifier("parameter", name)
            p = sp.symbols(name)
            self.parameters.append(p)
            symbols.append(p)
        if len(symbols) == 1:
            return symbols[0]
        return tuple(symbols)

    def _set_dynamics_equation(self, equation):
        if equation.state not in self.states:
            raise ValueError(f"Unknown state: {equation.state}")
        if self.dynamics_mode is None:
            self.dynamics_mode = equation.mode
        elif self.dynamics_mode != equation.mode:
            raise ValueError("Cannot mix Dot and Next dynamics in one model")

        expr = sp.sympify(equation.rhs)
        self._validate_declared_symbols("dynamics", expr)

        rhs_map = self.dynamics_rhs if equation.mode == "dot" else self.next_state_rhs
        if equation.state in rhs_map:
            raise ValueError(f"Dynamics already specified for state: {equation.state}")
        rhs_map[equation.state] = expr

    def _is_numeric_expr(self, expr):
        return len(sp.sympify(expr).free_symbols) == 0

    def _validate_numeric_positive(self, label, expr):
        if self._is_numeric_expr(expr) and float(sp.N(expr)) <= 0.0:
            raise ValueError(f"{label} must be positive for outside quadratic constraints")

    def _validate_numeric_psd(self, Q_mat):
        entries = list(Q_mat)
        if any(not self._is_numeric_expr(entry) for entry in entries):
            return
        if Q_mat != Q_mat.T:
            raise ValueError("Q must be symmetric PSD for quadratic constraints")
        evals = Q_mat.eigenvals()
        for eig in evals:
            if float(sp.N(eig)) < -1e-12:
                raise ValueError("Q must be PSD for quadratic constraints")

    def minimize(self, *exprs):
        """
        Add term to Lagrange cost function
        """
        for expr in exprs:
            expr = sp.sympify(expr)
            self._validate_declared_symbols("objective", expr)
            self.objective += expr

    def _flatten_expr_list(self, value):
        if isinstance(value, sp.MatrixBase):
            return [sp.sympify(item) for item in value]
        if isinstance(value, (list, tuple)):
            result = []
            for item in value:
                result.extend(self._flatten_expr_list(item))
            return result
        return [sp.sympify(value)]

    def _is_sequence_like(self, value):
        return isinstance(value, (list, tuple, sp.MatrixBase))

    def _validate_residual_weight(self, weight):
        weight_expr = sp.sympify(weight)
        self._validate_declared_symbols("residual weight", weight_expr)
        if self._is_numeric_expr(weight_expr) and float(sp.N(weight_expr)) < 0.0:
            raise ValueError("residual weight must be non-negative")
        decision_symbols = set(self.states) | set(self.controls)
        if weight_expr.free_symbols.intersection(decision_symbols):
            raise ValueError("residual weight must not depend on state or control variables")
        return weight_expr

    def _validate_soft_constraint_weight(self, weight):
        weight_expr = sp.sympify(weight)
        self._validate_declared_symbols("soft constraint weight", weight_expr)
        if self._is_numeric_expr(weight_expr) and float(sp.N(weight_expr)) < 0.0:
            raise ValueError("soft constraint weight must be non-negative")
        decision_symbols = set(self.states) | set(self.controls)
        if weight_expr.free_symbols.intersection(decision_symbols):
            raise ValueError("soft constraint weight must not depend on state or control variables")
        return weight_expr

    def add_residual(self, residual, weight=1.0):
        """
        Add least-squares residual cost terms:
            0.5 * weight_i * residual_i^2

        `residual` may be a scalar, list/tuple, or SymPy Matrix. `weight` may be
        a scalar broadcast to every residual or a same-length diagonal weight
        list/tuple/Matrix. Dense weight matrices are intentionally not supported.
        """
        residuals = self._flatten_expr_list(residual)
        if not residuals:
            raise ValueError("add_residual requires at least one residual")

        weight_is_sequence = self._is_sequence_like(weight)
        weights = self._flatten_expr_list(weight)
        if not weight_is_sequence and len(weights) == 1:
            weights = weights * len(residuals)
        elif len(weights) != len(residuals):
            raise ValueError("residual weight length must match residual length")

        for residual_expr, weight_expr in zip(residuals, weights):
            self._validate_declared_symbols("residual", residual_expr)
            self.residuals.append(sp.sympify(residual_expr))
            self.residual_weights.append(self._validate_residual_weight(weight_expr))

    def _least_squares_objective(self, substitutions=None):
        total = sp.sympify(0)
        for residual, weight in zip(self.residuals, self.residual_weights):
            r_expr = residual
            w_expr = weight
            if substitutions:
                r_expr = sp.simplify(r_expr.subs(substitutions))
                w_expr = sp.simplify(w_expr.subs(substitutions))
            total += sp.Rational(1, 2) * w_expr * r_expr**2
        return sp.simplify(total)

    def _total_objective(self, substitutions=None):
        general = sp.sympify(self.objective)
        if substitutions:
            general = sp.simplify(general.subs(substitutions))
        return sp.simplify(general + self._least_squares_objective(substitutions))

    def _fingerprint_token(self, value):
        if isinstance(value, str):
            return repr(value)
        if isinstance(value, bool) or isinstance(value, int) or isinstance(value, float):
            return repr(value)
        if isinstance(value, sp.MatrixBase):
            rows = [
                ",".join(self._fingerprint_token(value[row, col]) for col in range(value.cols))
                for row in range(value.rows)
            ]
            return f"Matrix({value.rows},{value.cols})[" + ";".join(rows) + "]"
        if isinstance(value, (list, tuple)):
            return "[" + ",".join(self._fingerprint_token(item) for item in value) + "]"
        if isinstance(value, dict):
            items = []
            for key in sorted(value.keys()):
                items.append(f"{self._fingerprint_token(key)}:{self._fingerprint_token(value[key])}")
            return "{" + ",".join(items) + "}"
        if isinstance(value, sp.Basic):
            return sp.srepr(value)
        return repr(value)

    def _compute_model_fingerprint(self, integrator_type):
        parts = []

        def add(label, value):
            parts.append(f"{label}={self._fingerprint_token(value)}")

        add("schema", "MiniModelFingerprintV2")
        add("model", self.name)
        add("integrator", integrator_type)
        add("use_fused_riccati", self.use_fused_riccati)
        add("states", [s.name for s in self.states])
        add("controls", [u.name for u in self.controls])
        add("parameters", [p.name for p in self.parameters])
        add("dynamics_mode", self.dynamics_mode)
        for state in self.states:
            add(f"dot:{state.name}", self.dynamics_rhs.get(state, 0))
            add(f"next:{state.name}", self.next_state_rhs.get(state, 0))
        add("objective", self.objective)
        add("residuals", self.residuals)
        add("residual_weights", self.residual_weights)
        add("constraints", self.constraints)
        add("true_constraints", self.true_constraints)
        add("constraint_include_terminal", self.constraint_include_terminal)
        add("soft_constraints", self.soft_constraints)
        add("special_constraints", self.special_constraints)

        digest = hashlib.sha256("\n".join(parts).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False)

    def _residual_gauss_newton_hessian(self, xu_vec, substitutions=None):
        dim = xu_vec.rows
        hess = sp.zeros(dim, dim)
        for residual, weight in zip(self.residuals, self.residual_weights):
            r_expr = residual
            w_expr = weight
            if substitutions:
                r_expr = sp.simplify(r_expr.subs(substitutions))
                w_expr = sp.simplify(w_expr.subs(substitutions))
            jac = sp.Matrix([r_expr]).jacobian(xu_vec)
            hess += w_expr * (jac.T * jac)
        return sp.simplify(hess)

    def _flatten_constraint_args(self, value):
        if isinstance(value, DynamicsEquation):
            return [value]
        if isinstance(value, (sp.LessThan, sp.GreaterThan, sp.Equality)):
            return [value]
        if isinstance(value, sp.MatrixBase):
            return [item for item in value]
        if isinstance(value, (list, tuple)):
            result = []
            for item in value:
                result.extend(self._flatten_constraint_args(item))
            return result
        return [value]

    def _sequence_items(self, value):
        if isinstance(value, sp.MatrixBase):
            return [item for item in value]
        if isinstance(value, (list, tuple)):
            return list(value)
        return None

    def _normalize_row_soft_entries(self, row_index, weight, loss):
        if weight is None:
            return []

        weight_items = self._sequence_items(weight)
        loss_items = self._sequence_items(loss)

        if loss_items is None:
            if weight_items is not None:
                if len(weight_items) != 1:
                    raise ValueError("soft constraint weight/loss lengths must match")
                weight_items = [weight_items[0]]
            else:
                weight_items = [weight]
            loss_items = [loss]
        else:
            if weight_items is None:
                weight_items = [weight] * len(loss_items)
            if len(weight_items) != len(loss_items):
                raise ValueError("soft constraint weight/loss lengths must match")

        entries = []
        seen_losses = set()
        for weight_item, loss_item in zip(weight_items, loss_items):
            if loss_item not in ("L1", "L2"):
                raise ValueError("soft constraint loss must be L1 or L2")
            if loss_item in seen_losses:
                raise ValueError("duplicate soft constraint loss for one row")
            seen_losses.add(loss_item)

            weight_expr = self._validate_soft_constraint_weight(weight_item)
            entries.append({
                'index': row_index,
                'type': loss_item,
                'weight': weight_expr
            })
        return entries

    def _row_soft_specs(self, row_count, weight, loss):
        if weight is None:
            return [(None, None)] * row_count

        weight_items = self._sequence_items(weight)
        loss_items = self._sequence_items(loss)

        if row_count > 1 and weight_items is not None and len(weight_items) == row_count:
            row_weights = weight_items
        else:
            row_weights = [weight] * row_count

        if row_count > 1 and loss_items is not None and len(loss_items) == row_count:
            row_losses = loss_items
        else:
            row_losses = [loss] * row_count

        if len(row_weights) != row_count or len(row_losses) != row_count:
            raise ValueError("soft constraint weight/loss row counts must match constraints")
        return list(zip(row_weights, row_losses))

    def subject_to(self, *constraints, weight=None, loss='L2', include_terminal=True):
        """
        Add inequality constraint.
        Accepts: 
        - expr <= 0
        - expr >= 0
        - expr (assumed <= 0)
        
        If weight > 0 is provided, marks the constraint as "Soft".
        This does NOT modify the objective function directly.
        Instead, it registers metadata so the Solver can apply Dual Regularization (L2) 
        or Dual Bounding (L1) during the solve phase.
        """
        constraint_rows = []
        for constraint_arg in constraints:
            constraint_rows.extend(self._flatten_constraint_args(constraint_arg))

        soft_specs = self._row_soft_specs(len(constraint_rows), weight, loss)

        for constraint, (row_weight, row_loss) in zip(constraint_rows, soft_specs):
            if isinstance(constraint, DynamicsEquation):
                self._set_dynamics_equation(constraint)
                continue
            if isinstance(constraint, (bool, sp.Equality)):
                raise ValueError("Use Dot/Next dynamics syntax, e.g. Dot(state) == expr or "
                                 "Next(state) == expr; "
                                 "general equality constraints are not supported")

            expr = constraint
            if isinstance(constraint, sp.LessThan): # lhs <= rhs -> lhs - rhs <= 0
                expr = constraint.lhs - constraint.rhs
            elif isinstance(constraint, sp.GreaterThan): # lhs >= rhs -> rhs - lhs <= 0
                expr = constraint.rhs - constraint.lhs

            expr = sp.sympify(expr)
            self._validate_declared_symbols("constraint", expr)
                
            # Add to constraints list
            self.constraints.append(expr)
            self.true_constraints.append(expr)
            self.constraint_include_terminal.append(bool(include_terminal))
            idx = len(self.constraints) - 1

            self.soft_constraints.extend(
                self._normalize_row_soft_entries(idx, row_weight, row_loss))

    def subject_to_quad(self, Q, x, center=None, rhs=0.0, sense='<=', type='outside',
                        linearize_at_boundary=False, rhs_mode='quadratic',
                        include_terminal=True):
        """
        Add a quadratic constraint: (x-center)^T Q (x-center) {sense} rhs.

        By default, rhs_mode='quadratic' generates a quadratic-form constraint:

            (x-center)^T Q (x-center) {sense} rhs

        With
        rhs_mode='norm2', rhs is interpreted as the right-hand side of a
        Euclidean norm constraint:

            sqrt((x-center)^T Q (x-center) + eps) - rhs <= 0

        This is the preferred form when the right-hand side is a decision
        variable or parameter, because the squared form q(x) - rhs**2 <= 0 has
        the same feasible set only when rhs >= 0 and loses the convex cone
        expression used by the exact Hessian path.

        MiniModel can statically reject negative numeric rhs values and
        non-PSD numeric Q matrices. If rhs or Q contains symbolic parameters,
        the model author must ensure rhs >= 0 and Q is PSD over the operating
        domain, for example by adding explicit model constraints.
        """
        if rhs_mode not in ('quadratic', 'norm2'):
            raise ValueError("rhs_mode must be 'quadratic' or 'norm2'")

        # Helper to process Q
        if not isinstance(Q, sp.Matrix):
            Q_mat = sp.Matrix(Q)
        else:
            Q_mat = Q
            
        x_vec = sp.Matrix(x)
        self._validate_declared_symbols("quadratic constraint variables", x_vec)
        
        if center is None:
            c_vec = sp.Matrix([0]*x_vec.rows)
        else:
            c_vec = sp.Matrix(center)
            if c_vec.rows != x_vec.rows:
                raise ValueError("Dimension mismatch in center and x")
            self._validate_declared_symbols("quadratic constraint center", c_vec)
            
        self._validate_declared_symbols("quadratic constraint Q", Q_mat)
        self._validate_declared_symbols("quadratic constraint rhs", rhs)

        if x_vec.rows != Q_mat.shape[0] or Q_mat.shape[0] != Q_mat.shape[1]:
             raise ValueError("Dimension mismatch in Q and x")

        # Form the quadratic term: (x-c)^T Q (x-c)
        diff = x_vec - c_vec
        quad_term = (diff.T * Q_mat * diff)[0]
        
        # Logic for Robust Formulation
        is_exclusion = (sense == '>=' or type == 'outside')
        if rhs_mode == 'norm2':
            if linearize_at_boundary:
                raise ValueError("linearize_at_boundary requires rhs_mode='quadratic'")
            self._validate_numeric_psd(Q_mat)
            epsilon = 1e-10
            rhs_expr = sp.sympify(rhs)
            if self._is_numeric_expr(rhs_expr) and float(sp.N(rhs_expr)) < 0.0:
                raise ValueError("norm2 rhs must be non-negative")
            robust_dist = sp.sqrt(quad_term + epsilon)
            if is_exclusion:
                self.constraints.append(rhs_expr - robust_dist)
                self.true_constraints.append(rhs_expr - robust_dist)
            else:
                self.constraints.append(robust_dist - rhs_expr)
                self.true_constraints.append(robust_dist - rhs_expr)
            self.constraint_include_terminal.append(bool(include_terminal))
            return

        if is_exclusion:
            self._validate_numeric_positive("rhs", rhs)
            self._validate_numeric_psd(Q_mat)
        
        if is_exclusion:
            if linearize_at_boundary:
                epsilon = 1e-6
                true_expr = sp.sqrt(rhs) - sp.sqrt(quad_term + epsilon)
                xp_syms = [sp.symbols(f"xp_{len(self.special_constraints)}_{i}") for i in range(x_vec.rows)]
                xp_vec = sp.Matrix(xp_syms)
                
                # Gradient at boundary: 2 Q (xp - c)
                grad_at_boundary = 2 * Q_mat * (xp_vec - c_vec)
                
                # Linearized Constraint: - grad^T (x - xp) <= 0
                boundary_linear_expr = - (grad_at_boundary.T * (x_vec - xp_vec))[0]
                
                self.constraints.append(boundary_linear_expr)
                self.true_constraints.append(true_expr)
                self.constraint_include_terminal.append(bool(include_terminal))
                
                # Store info to generate the xp calculation code
                self.special_constraints.append({
                    'type': 'quad_boundary_proj',
                    'index': len(self.constraints) - 1,
                    'xp_syms': xp_syms,
                    'Q': Q_mat,
                    'c': c_vec,
                    'x': x_vec,
                    'rhs': rhs
                })
                
            else:
                # Reformulate: sqrt(quad_term + eps) >= sqrt(rhs)
                # -> sqrt(rhs) - sqrt(quad_term + eps) <= 0
                epsilon = 1e-6 # Tighter eps
                robust_dist = sp.sqrt(quad_term + epsilon)
                robust_rhs = sp.sqrt(rhs)
                self.constraints.append(robust_rhs - robust_dist)
                self.true_constraints.append(robust_rhs - robust_dist)
                self.constraint_include_terminal.append(bool(include_terminal))
        else:
            # Standard form
            if sense == '<=':
                self.constraints.append(quad_term - rhs)
                self.true_constraints.append(quad_term - rhs)
            else:
                self.constraints.append(rhs - quad_term)
                self.true_constraints.append(rhs - quad_term)
            self.constraint_include_terminal.append(bool(include_terminal))

    @staticmethod
    def _collect_free_symbols(expressions):
        used = set()

        def visit(item):
            if item is None:
                return
            if isinstance(item, sp.MatrixBase):
                for entry in item:
                    visit(entry)
            elif isinstance(item, (list, tuple, set)):
                for entry in item:
                    visit(entry)
            elif hasattr(item, 'free_symbols'):
                used.update(item.free_symbols)

        visit(expressions)
        return used

    def _generate_unpack_block(self, source="stage", expressions=None, already_unpacked=None, indent="        "):
        code = ""
        used = None if expressions is None else self._collect_free_symbols(expressions)
        skip = set() if already_unpacked is None else set(already_unpacked)
        unpacked_now = set()

        def should_unpack(sym):
            if sym in skip:
                return False
            if used is None:
                return True
            return sym in used

        if source == "stage":
            for i, s in enumerate(self.states):
                if should_unpack(s):
                    code += f"{indent}T {s} = ms_iter.x({i});\n"
                    unpacked_now.add(s)
            for i, u in enumerate(self.controls):
                if should_unpack(u):
                    code += f"{indent}T {u} = ms_iter.u({i});\n"
                    unpacked_now.add(u)
            for i, p in enumerate(self.parameters):
                if should_unpack(p):
                    code += f"{indent}T {p} = ms_prob.p({i});\n"
                    unpacked_now.add(p)
        elif source == "prob":
            unpacked_p = False
            for i, p in enumerate(self.parameters):
                if should_unpack(p):
                    code += f"{indent}T {p} = ms_prob.p({i});\n"
                    unpacked_now.add(p)
                    unpacked_p = True
            if not unpacked_p:
                code += f"{indent}(void)ms_prob;\n"
        else:
            # Source from function args x_in, u_in, p_in
            unpacked_x = False
            for i, s in enumerate(self.states):
                if should_unpack(s):
                    code += f"{indent}T {s} = x_in({i});\n"
                    unpacked_now.add(s)
                    unpacked_x = True
            if not unpacked_x:
                code += f"{indent}(void)x_in;\n"

            unpacked_u = False
            for i, u in enumerate(self.controls):
                if should_unpack(u):
                    code += f"{indent}T {u} = u_in({i});\n"
                    unpacked_now.add(u)
                    unpacked_u = True
            if not unpacked_u:
                code += f"{indent}(void)u_in;\n"

            unpacked_p = False
            for i, p in enumerate(self.parameters):
                if should_unpack(p):
                    code += f"{indent}T {p} = p_in({i});\n"
                    unpacked_now.add(p)
                    unpacked_p = True
            if not unpacked_p:
                code += f"{indent}(void)p_in;\n"
        return code, unpacked_now

    def _generate_assign_block(self, owner, assignments, reduced, indent="        "):
        code = ""
        clear_names = [
            name
            for name, idx, rows, cols in assignments
            if idx < len(reduced) and rows * cols > 0 and not self._packet_fully_assigned(reduced[idx], rows, cols)
        ]
        if clear_names:
            code += self._emit_clear_block(
                owner,
                clear_names,
                "Clear generated output packets; nonzero entries are assigned below.",
                indent=indent,
            )
        for name, idx, rows, cols in assignments:
            if idx >= len(reduced) or rows * cols == 0:
                continue
            mat = reduced[idx]
            code += f"\n{indent}// {name}\n"
            code += self._emit_sparse_packet_assign(owner, name, mat, rows, cols, indent=indent)
        return code

    @staticmethod
    def _is_nonzero_expr(expr):
        return sp.sympify(expr).is_zero is not True

    @staticmethod
    def _matrix_entry(mat, rows, cols, r, c):
        if rows == 1 or cols == 1:
            return mat[r] if rows > 1 else mat[c]
        return mat[r, c]

    def _packet_fully_assigned(self, mat, rows, cols):
        if rows * cols == 0:
            return False
        for r in range(rows):
            for c in range(cols):
                if not self._is_nonzero_expr(self._matrix_entry(mat, rows, cols, r, c)):
                    return False
        return True

    def _emit_cse_assignments(self, replacements, indent="        "):
        code = ""
        for name, val in replacements:
            code += f"{indent}T {name} = {sp.ccode(val)};\n"
        return code

    def _emit_clear_block(self, owner, names, comment, indent="        "):
        if not names:
            return ""
        code = f"\n{indent}// {comment}\n"
        for name in names:
            code += f"{indent}{owner}.{name}.setZero();\n"
        return code

    def _emit_sparse_packet_assign(self, owner, name, mat, rows, cols, indent="        "):
        code = ""
        for r in range(rows):
            for c in range(cols):
                val = self._matrix_entry(mat, rows, cols, r, c)
                if self._is_nonzero_expr(val):
                    code += f"{indent}{owner}.{name}({r},{c}) = {sp.ccode(val)};\n"
        return code

    def _emit_sparse_packet_add_if(
        self,
        owner,
        name,
        mat,
        rows,
        cols,
        condition,
        indent="        ",
    ):
        code = ""
        for r in range(rows):
            for c in range(cols):
                val = self._matrix_entry(mat, rows, cols, r, c)
                if self._is_nonzero_expr(val):
                    code += f"{indent}if constexpr ({condition}) {owner}.{name}({r},{c}) += {sp.ccode(val)};\n"
        return code

    def _generate_special_constraint_preamble(self):
        code = "\n        // --- Special Constraints Pre-Calculation ---\n"
        for local_idx, info in enumerate(self.special_constraints):
            if info['type'] == 'quad_boundary_proj':
                x_vec = info['x']
                c_vec = info['c']
                Q_mat = info['Q']
                diff = x_vec - c_vec
                d2_expr = (diff.T * Q_mat * diff)[0]
                rhs_val = info['rhs']

                d2_name = f"d2_{local_idx}"
                rhs_name = f"rhs_{local_idx}"
                scale_name = f"scale_{local_idx}"

                code += f"        T {d2_name} = {sp.ccode(d2_expr)};\n"
                code += f"        T {rhs_name} = {sp.ccode(rhs_val)};\n"
                code += f"        T {scale_name} = sqrt({rhs_name} / ({d2_name} + 1e-9));\n"

                for i, xp_sym in enumerate(info['xp_syms']):
                    offset_expr = x_vec[i] - c_vec[i]
                    code += f"        T {xp_sym} = {sp.ccode(c_vec[i])} + {scale_name} * ({sp.ccode(offset_expr)});\n"
        return code

    def _terminal_substitutions(self):
        return {u: 0 for u in self.controls}

    def _has_any_nonzero(self, mats):
        for mat in mats:
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    if self._is_nonzero_expr(self._matrix_entry(mat, mat.shape[0], mat.shape[1], r, c)):
                        return True
        return False

    def _generate_values_body(self, terminal=False):
        nc = len(self.constraints)
        u_zero = self._terminal_substitutions() if terminal else None

        objective_expr = self._total_objective(u_zero)
        if terminal:
            g_qp_list = [
                sp.simplify(c.subs(u_zero)) if self.constraint_include_terminal[i] else sp.Integer(0)
                for i, c in enumerate(self.constraints)
            ]
            g_true_list = [
                sp.simplify(c.subs(u_zero)) if self.constraint_include_terminal[i] else sp.Integer(0)
                for i, c in enumerate(self.true_constraints)
            ]
        else:
            g_qp_list = list(self.constraints)
            g_true_list = list(self.true_constraints)

        has_special = len(self.special_constraints) > 0 and nc > 0
        unpack_exprs = [objective_expr]
        if nc > 0:
            unpack_exprs.extend(g_true_list)
            if has_special:
                unpack_exprs.extend(g_qp_list)
                for info in self.special_constraints:
                    unpack_exprs.extend([info['x'], info['Q'], info['c'], sp.sympify(info['rhs'])])

        code = "        (void)ms_prob;\n"
        unpack_code, _ = self._generate_unpack_block(source="stage", expressions=unpack_exprs)
        code += unpack_code
        if has_special:
            code += self._generate_special_constraint_preamble()

        obj_mat = sp.Matrix([objective_expr])
        if nc == 0:
            repl_val, reduced_val = sp.cse([obj_mat], symbols=sp.numbered_symbols("tmp_v"))
            code += "\n"
            code += self._emit_cse_assignments(repl_val)
            code += f"        ms_iter.cost_unscaled = {sp.ccode(reduced_val[0][0])};\n"
            code += "        ms_iter.cost = ms_iter.cost_unscaled;\n"
        elif not has_special:
            g_true_mat = sp.Matrix(g_true_list)
            repl_val, reduced_val = sp.cse(
                [obj_mat, g_true_mat], symbols=sp.numbered_symbols("tmp_v"))
            code += "\n"
            code += self._emit_cse_assignments(repl_val)
            code += f"        ms_iter.cost_unscaled = {sp.ccode(reduced_val[0][0])};\n"
            code += "        ms_iter.cost = ms_iter.cost_unscaled;\n"
            code += self._generate_assign_block("ms_iter", [("g_unscaled", 1, nc, 1)], reduced_val)
            code += "        ms_iter.g_true = ms_iter.g_unscaled;\n"
            code += "        ms_iter.g_val = ms_iter.g_unscaled;\n"
        else:
            g_qp_mat = sp.Matrix(g_qp_list)
            g_true_mat = sp.Matrix(g_true_list)
            repl_val, reduced_val = sp.cse(
                [obj_mat, g_qp_mat, g_true_mat], symbols=sp.numbered_symbols("tmp_v"))
            code += "\n"
            code += self._emit_cse_assignments(repl_val)
            code += f"        ms_iter.cost_unscaled = {sp.ccode(reduced_val[0][0])};\n"
            code += "        ms_iter.cost = ms_iter.cost_unscaled;\n"
            code += self._generate_assign_block(
                "ms_iter",
                [("g_val", 1, nc, 1), ("g_unscaled", 2, nc, 1)],
                reduced_val,
            )
            code += "        ms_iter.g_true = ms_iter.g_unscaled;\n"

        if terminal:
            code += "        ms_iter.f_resid.setZero();\n"
        return code

    def _generate_soc_constraints_body(self):
        code = "        eval_stage_values<T>(ms_trial, ms_prob);\n"
        projected = [
            info for info in self.special_constraints
            if info['type'] == 'quad_boundary_proj'
        ]
        if not projected:
            code += "        (void)ms_active;\n"
            return code

        active_map = {}
        trial_map = {}
        active_used = set()
        trial_used = set()

        for info in projected:
            active_used.update(
                self._collect_free_symbols([info['x'], info['Q'], info['c'], sp.sympify(info['rhs'])]))
            trial_used.update(self._collect_free_symbols([info['x']]))

        for sym in list(self.states) + list(self.controls) + list(self.parameters):
            active_sym = sp.symbols(f"soc_active_{sym.name}")
            trial_sym = sp.symbols(f"soc_trial_{sym.name}")
            active_map[sym] = active_sym
            trial_map[sym] = trial_sym

        for i, sym in enumerate(self.states):
            if sym in active_used:
                code += f"        T {active_map[sym]} = ms_active.x({i});\n"
        for i, sym in enumerate(self.controls):
            if sym in active_used:
                code += f"        T {active_map[sym]} = ms_active.u({i});\n"
        for i, sym in enumerate(self.parameters):
            if sym in active_used:
                code += f"        T {active_map[sym]} = ms_prob.p({i});\n"

        for i, sym in enumerate(self.states):
            if sym in trial_used:
                code += f"        T {trial_map[sym]} = ms_trial.x({i});\n"
        for i, sym in enumerate(self.controls):
            if sym in trial_used:
                code += f"        T {trial_map[sym]} = ms_trial.u({i});\n"
        for i, sym in enumerate(self.parameters):
            if sym in trial_used:
                code += f"        T {trial_map[sym]} = ms_prob.p({i});\n"

        for local_idx, info in enumerate(projected):
            x_active = info['x'].xreplace(active_map)
            x_trial = info['x'].xreplace(trial_map)
            c_active = info['c'].xreplace(active_map)
            q_active = info['Q'].xreplace(active_map)
            rhs_active = sp.sympify(info['rhs']).xreplace(active_map)

            diff_active = x_active - c_active
            d2_expr = (diff_active.T * q_active * diff_active)[0]
            rhs_name = f"soc_rhs_{local_idx}"
            d2_name = f"soc_d2_{local_idx}"
            scale_name = f"soc_scale_{local_idx}"

            code += f"        T {d2_name} = {sp.ccode(d2_expr)};\n"
            code += f"        T {rhs_name} = {sp.ccode(rhs_active)};\n"
            code += f"        T {scale_name} = sqrt({rhs_name} / ({d2_name} + 1e-9));\n"

            xp_syms = [sp.symbols(f"soc_xp_{local_idx}_{i}") for i in range(info['x'].rows)]
            xp_vec = sp.Matrix(xp_syms)
            for i, xp_sym in enumerate(xp_syms):
                offset_expr = x_active[i] - c_active[i]
                code += (
                    f"        T {xp_sym} = {sp.ccode(c_active[i])} + {scale_name} "
                    f"* ({sp.ccode(offset_expr)});\n"
                )

            grad_at_boundary = 2 * q_active * (xp_vec - c_active)
            soc_residual = -(grad_at_boundary.T * (x_trial - xp_vec))[0]
            code += f"        ms_trial.g_val({info['index']}) = {sp.ccode(soc_residual)};\n"

        return code

    def _classify_constraint_rows(self, x_vec, u_vec):
        nc = len(self.constraints)
        nx = len(self.states)
        nu = len(self.controls)
        special_indices = {info['index'] for info in self.special_constraints}
        row_meta = []
        general_indices = []

        if nc == 0:
            return row_meta, general_indices

        g_mat = sp.Matrix(self.constraints)
        C_full = g_mat.jacobian(x_vec)
        D_full = g_mat.jacobian(u_vec)

        for i in range(nc):
            classified = None
            if i not in special_indices:
                nonzeros = []
                for j in range(nx):
                    val = sp.simplify(C_full[i, j])
                    if self._is_nonzero_expr(val):
                        nonzeros.append(("BOX_STATE", j, val))
                for j in range(nu):
                    val = sp.simplify(D_full[i, j])
                    if self._is_nonzero_expr(val):
                        nonzeros.append(("BOX_CONTROL", j, val))
                if len(nonzeros) == 1:
                    kind, var_idx, deriv_expr = nonzeros[0]
                    terminal_compatible = (
                        self.constraint_include_terminal[i] or kind == "BOX_CONTROL"
                    )
                    if terminal_compatible and len(deriv_expr.free_symbols) == 0:
                        coeff_val = float(sp.N(deriv_expr))
                        if math.isfinite(coeff_val) and coeff_val != 0.0:
                            classified = {
                                "kind": kind,
                                "index": var_idx,
                                "coeff": coeff_val,
                            }

            if classified is not None:
                row_meta.append(classified)
            else:
                gen_idx = len(general_indices)
                general_indices.append(i)
                row_meta.append({
                    "kind": "GENERAL",
                    "index": gen_idx,
                    "coeff": 0.0,
                })

        return row_meta, general_indices

    def _generate_linearization_section(self, x_vec, u_vec, general_indices, terminal=False):
        nx = len(self.states)
        nu = len(self.controls)
        nc = len(self.constraints)
        nc_gen = len(general_indices)
        xu_vec = sp.Matrix.vstack(x_vec, u_vec)
        u_zero = self._terminal_substitutions() if terminal else None

        total_objective = self._total_objective(u_zero)
        if terminal:
            general_objective = sp.simplify(sp.sympify(self.objective).subs(u_zero))
            con_list = [
                sp.simplify(c.subs(u_zero)) if self.constraint_include_terminal[i] else sp.Integer(0)
                for i, c in enumerate(self.constraints)
            ]
        else:
            general_objective = sp.sympify(self.objective)
            con_list = list(self.constraints)

        gen_con_list = [con_list[i] for i in general_indices]
        g_gen_mat = sp.Matrix(gen_con_list) if nc_gen > 0 else sp.Matrix.zeros(0, 1)
        C_expr = g_gen_mat.jacobian(x_vec) if nc_gen > 0 else sp.Matrix.zeros(0, nx)
        D_expr = g_gen_mat.jacobian(u_vec) if nc_gen > 0 else sp.Matrix.zeros(0, nu)

        grad_cost = sp.Matrix([total_objective]).jacobian(xu_vec).T
        q_grad = grad_cost[:nx, :]
        r_grad = grad_cost[nx:, :]

        hess_cost_exact = sp.hessian(total_objective, xu_vec)
        hess_cost_gn = sp.hessian(general_objective, xu_vec)
        hess_cost_gn += self._residual_gauss_newton_hessian(xu_vec, u_zero)
        hess_cost_delta = sp.simplify(hess_cost_exact - hess_cost_gn)
        Q_hess_gn = hess_cost_gn[:nx, :nx]
        R_hess_gn = hess_cost_gn[nx:, nx:]
        H_hess_gn = hess_cost_gn[nx:, :nx]

        lam_sym = [sp.symbols(f"lam_{i}") for i in range(nc)]
        hess_con_total = sp.zeros(nx + nu, nx + nu)
        if nc_gen > 0:
            for i in general_indices:
                hess_con_total += lam_sym[i] * sp.hessian(con_list[i], xu_vec)

        hess_mode1_delta = sp.simplify(hess_cost_delta + hess_con_total)
        Q_hess_delta = hess_mode1_delta[:nx, :nx]
        R_hess_delta = hess_mode1_delta[nx:, nx:]
        H_hess_delta = hess_mode1_delta[nx:, :nx]

        base_packets = [q_grad, r_grad, Q_hess_gn, R_hess_gn, H_hess_gn, C_expr, D_expr]
        base_syms = self._collect_free_symbols(base_packets)
        needs_special_preamble = False
        if self.special_constraints:
            for info in self.special_constraints:
                if any(xp in base_syms for xp in info['xp_syms']):
                    needs_special_preamble = True
                    break

        unpack_exprs = list(base_packets)
        if needs_special_preamble:
            for info in self.special_constraints:
                unpack_exprs.extend([info['x'], info['Q'], info['c'], sp.sympify(info['rhs'])])

        repl_base, reduced_base = sp.cse(base_packets, symbols=sp.numbered_symbols("tmp_l"))

        fn_name = "eval_terminal_linearization" if terminal else "eval_stage_linearization"
        label_prefix = "terminal " if terminal else ""

        code = "template<typename T, int Mode>\n"
        code += f"    static void {fn_name}(\n"
        code += "        const StageIterate<T, NX, NU, NC>& ms_iter,\n"
        code += "        const StageProblemData<T, NC, NP>& ms_prob,\n"
        code += "        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)\n"
        code += "    {\n"
        code += "        (void)ms_iter;\n"
        code += "        (void)ms_prob;\n"
        unpack_code, unpacked_base = self._generate_unpack_block(
            source="stage", expressions=unpack_exprs)
        code += unpack_code
        if needs_special_preamble:
            code += self._generate_special_constraint_preamble()

        if repl_base:
            code += "\n"
            code += self._emit_cse_assignments(repl_base)

        if terminal:
            code += self._emit_clear_block(
                "ms_lin",
                ["A", "B"],
                "Terminal stage has no outgoing dynamics transition.",
            )

        code += self._generate_assign_block(
            "ms_lin",
            [("q", 0, nx, 1), ("r", 1, nu, 1), ("C", 5, nc_gen, nx), ("D", 6, nc_gen, nu)],
            reduced_base,
        )

        hess_targets = [
            name for name, dim_r, dim_c in (("Q", nx, nx), ("R", nu, nu), ("H", nu, nx))
            if dim_r * dim_c > 0
        ]
        code += self._emit_clear_block(
            "ms_lin",
            hess_targets,
            "Clear Hessian packets; nonzero entries are assigned below.",
        )
        for name, mat_gn in zip(("Q", "R", "H"), reduced_base[2:5]):
            rows, cols = mat_gn.shape
            if rows * cols == 0:
                continue
            code += f"\n        // {label_prefix}{name} (Mode 0=GN)\n"
            code += self._emit_sparse_packet_assign("ms_lin", name, mat_gn, rows, cols)

        delta_packets = [Q_hess_delta, R_hess_delta, H_hess_delta]
        if self._has_any_nonzero(delta_packets):
            code += "\n        if constexpr (Mode == 1) {\n"
            delta_unpack, _ = self._generate_unpack_block(
                source="stage",
                expressions=delta_packets,
                already_unpacked=unpacked_base,
                indent="            ",
            )
            code += delta_unpack
            delta_syms = self._collect_free_symbols(delta_packets)
            for i in range(nc):
                s_lam = sp.symbols(f"lam_{i}")
                if s_lam in delta_syms:
                    code += f"            T lam_{i} = ms_iter.lam({i});\n"
            repl_delta, reduced_delta = sp.cse(
                delta_packets, symbols=sp.numbered_symbols("tmp_le"))
            if repl_delta:
                code += self._emit_cse_assignments(repl_delta, indent="            ")
            for name, mat_delta in zip(("Q", "R", "H"), reduced_delta):
                rows, cols = mat_delta.shape
                for r in range(rows):
                    for c in range(cols):
                        val = self._matrix_entry(mat_delta, rows, cols, r, c)
                        if self._is_nonzero_expr(val):
                            code += f"            ms_lin.{name}({r},{c}) += {sp.ccode(val)};\n"
            code += "        }\n"

        code += "    }"
        return code, r_grad

    def _generate_sparse_matmul(self, mat_symbol, non_zeros, input_name, output_name, R, C, common_dim):
        """
        Generates C++ code for: output = input * mat
        Exploits sparsity of mat (defined by non_zeros set).
        input: (common_dim x R)
        mat:   (R x C)
        output:(common_dim x C)
        """
        code = f"        {output_name}.setZero();\n"
        
        # Iterate over columns of the Right Matrix (Mat)
        for c in range(C):
            # Iterate over rows of the Right Matrix (Mat)
            for r in range(R):
                if (r, c) in non_zeros:
                    code += f"        // {mat_symbol}({r},{c}) contributes\n"
                    
                    # Fully unroll the inner loop (over rows of Input)
                    # For Riccati, common_dim is NX. 
                    # If NX <= 12, unrolling is safe and fast.
                    if common_dim <= 12:
                        for i in range(common_dim):
                            code += f"        {output_name}({i}, {c}) += {input_name}({i}, {r}) * kp.{mat_symbol}({r}, {c});\n"
                    else:
                         code += f"        for(int i=0; i<{common_dim}; ++i) {{\n"
                         code += f"            {output_name}(i, {c}) += {input_name}(i, {r}) * kp.{mat_symbol}({r}, {c});\n"
                         code += f"        }}\n"
        return code

    def _nonzero_pattern(self, mat, rows, cols):
        pattern = set()
        for r in range(rows):
            for c in range(cols):
                if sp.sympify(mat[r, c]).is_zero is not True:
                    pattern.add((r, c))
        return pattern

    def _identity_pattern(self, n):
        return {(i, i) for i in range(n)}

    def _matmul_pattern(self, lhs, rhs, rows, inner, cols):
        lhs_by_row = {}
        rhs_by_row = {}
        for r, c in lhs:
            lhs_by_row.setdefault(r, set()).add(c)
        for r, c in rhs:
            rhs_by_row.setdefault(r, set()).add(c)

        result = set()
        for r in range(rows):
            for k in lhs_by_row.get(r, ()):
                for c in rhs_by_row.get(k, ()):
                    result.add((r, c))
        return result

    def _inverse_pattern(self, pattern, n):
        reachable = [[False for _ in range(n)] for _ in range(n)]
        for i in range(n):
            reachable[i][i] = True
        for r, c in pattern:
            reachable[r][c] = True

        for k in range(n):
            for i in range(n):
                if not reachable[i][k]:
                    continue
                for j in range(n):
                    if reachable[k][j]:
                        reachable[i][j] = True

        return {(i, j) for i in range(n) for j in range(n) if reachable[i][j]}

    def _backward_euler_riccati_patterns(self, Jx_pattern, Ju_pattern, nx, nu):
        m_pattern = self._identity_pattern(nx) | Jx_pattern
        m_inv_pattern = self._inverse_pattern(m_pattern, nx)
        A_pattern = m_inv_pattern
        B_pattern = self._matmul_pattern(m_inv_pattern, Ju_pattern, nx, nx, nu)
        return A_pattern, B_pattern

    def _implicit_midpoint_riccati_patterns(self, Jx_pattern, Ju_pattern, nx, nu):
        m_minus_pattern = self._identity_pattern(nx) | Jx_pattern
        m_plus_pattern = self._identity_pattern(nx) | Jx_pattern
        m_inv_pattern = self._inverse_pattern(m_minus_pattern, nx)
        A_pattern = self._matmul_pattern(m_inv_pattern, m_plus_pattern, nx, nx, nx)
        B_pattern = self._matmul_pattern(m_inv_pattern, Ju_pattern, nx, nx, nu)
        return A_pattern, B_pattern

    def _gauss_legendre_2_riccati_patterns(self, Jx_pattern, Ju_pattern, nx, nu):
        n2 = 2 * nx
        jk_pattern = set()

        # J = [I - a11*dt*Jx,  -a12*dt*Jx]
        #     [-a21*dt*Jx,      I - a22*dt*Jx]
        for r in range(nx):
            jk_pattern.add((r, r))
            jk_pattern.add((nx + r, nx + r))
        for r, c in Jx_pattern:
            jk_pattern.add((r, c))
            jk_pattern.add((r, nx + c))
            jk_pattern.add((nx + r, c))
            jk_pattern.add((nx + r, nx + c))

        jk_inv_pattern = self._inverse_pattern(jk_pattern, n2)

        rhs_x_pattern = set()
        for r, c in Jx_pattern:
            rhs_x_pattern.add((r, c))
            rhs_x_pattern.add((nx + r, c))

        rhs_u_pattern = set()
        for r, c in Ju_pattern:
            rhs_u_pattern.add((r, c))
            rhs_u_pattern.add((nx + r, c))

        dK_dx_pattern = self._matmul_pattern(jk_inv_pattern, rhs_x_pattern, n2, n2, nx)
        dK_du_pattern = self._matmul_pattern(jk_inv_pattern, rhs_u_pattern, n2, n2, nu)

        A_pattern = self._identity_pattern(nx)
        for r, c in dK_dx_pattern:
            if r < nx:
                A_pattern.add((r, c))
            else:
                A_pattern.add((r - nx, c))

        B_pattern = set()
        for r, c in dK_du_pattern:
            if r < nx:
                B_pattern.add((r, c))
            else:
                B_pattern.add((r - nx, c))

        return A_pattern, B_pattern

    def _generate_implicit_riccati_patterns(self, integrator_type, Jx_cont, Ju_cont, nx, nu):
        """
        Conservative discrete A/B sparsity for implicit integrators.

        Implicit methods form inverse systems such as (I - dt*Jx)^-1. A sparse
        Jx can fill in through that inverse, so using the explicit integrator
        pattern is unsafe. Dispatch by the requested implicit method so future
        integrator-specific tightening stays local.
        """
        Jx_pattern = self._nonzero_pattern(Jx_cont, nx, nx)
        Ju_pattern = self._nonzero_pattern(Ju_cont, nx, nu)

        if integrator_type == 'EULER_IMPLICIT':
            return self._backward_euler_riccati_patterns(Jx_pattern, Ju_pattern, nx, nu)
        if integrator_type == 'GAUSS_LEGENDRE_2':
            return self._implicit_midpoint_riccati_patterns(Jx_pattern, Ju_pattern, nx, nu)
        if integrator_type == 'GAUSS_LEGENDRE_4':
            return self._gauss_legendre_2_riccati_patterns(Jx_pattern, Ju_pattern, nx, nu)

        raise ValueError(f"Unsupported implicit integrator: {integrator_type}")

    def _generate_fused_riccati_step(self, A_expr, B_expr, nx, nu):
        A_pattern = self._nonzero_pattern(A_expr, nx, nx)
        B_pattern = self._nonzero_pattern(B_expr, nx, nu)
        return self._generate_riccati_step_from_patterns(A_pattern, B_pattern, nx, nu)

    def _generate_riccati_step_from_patterns(self, A_pattern, B_pattern, nx, nu, label="Fused"):
        """
        Generates fused Riccati update kernel.
        Updates Qxx, Quu, Qux, qx, ru simultaneously.
        """
        print(f"Generating {label} Riccati Kernel (NX={nx}, NU={nu})...")
        
        # 1. Define Symbolic Variables
        
        # Vxx (Symmetric)
        Vxx = sp.zeros(nx, nx)
        for r in range(nx):
            for c in range(r, nx):
                s = sp.symbols(f"P_{r}_{c}")
                Vxx[r, c] = s
                Vxx[c, r] = s
        
        # Vx (Vector)
        Vx = sp.Matrix([sp.symbols(f"p_{r}") for r in range(nx)])
        
        # A (Sparse Structure)
        A_sym = sp.zeros(nx, nx)
        for r in range(nx):
            for c in range(nx):
                if (r, c) in A_pattern:
                    A_sym[r, c] = sp.symbols(f"A_{r}_{c}")
                    
        # B (Sparse Structure)
        B_sym = sp.zeros(nx, nu)
        for r in range(nx):
            for c in range(nu):
                if (r, c) in B_pattern:
                    B_sym[r, c] = sp.symbols(f"B_{r}_{c}")
                    
        # 2. Symbolic Computation
        # Use lazy evaluation, just building expression tree
        Update_Qxx = A_sym.T * Vxx * A_sym
        Update_Quu = B_sym.T * Vxx * B_sym
        Update_Qux = B_sym.T * Vxx * A_sym
        Update_qx  = A_sym.T * Vx
        Update_ru  = B_sym.T * Vx
        
        # 3. Extract expressions for all non-zeros for CSE
        # We only care about upper triangle for Hessian due to symmetry
        exprs_to_compute = []
        targets = [] # (matrix_name, row, col)
        
        # Qxx (Upper Tri)
        for r in range(nx):
            for c in range(r, nx):
                if sp.sympify(Update_Qxx[r, c]).is_zero is not True:
                    exprs_to_compute.append(Update_Qxx[r, c])
                    targets.append( ('Q_bar', r, c) )
                    
        # Quu (Upper Tri)
        for r in range(nu):
            for c in range(r, nu):
                if sp.sympify(Update_Quu[r, c]).is_zero is not True:
                    exprs_to_compute.append(Update_Quu[r, c])
                    targets.append( ('R_bar', r, c) )
                    
        # Qux (Full Matrix)
        for r in range(nu):
            for c in range(nx):
                if sp.sympify(Update_Qux[r, c]).is_zero is not True:
                    exprs_to_compute.append(Update_Qux[r, c])
                    targets.append( ('H_bar', r, c) )
                    
        # qx
        for r in range(nx):
            if sp.sympify(Update_qx[r]).is_zero is not True:
                exprs_to_compute.append(Update_qx[r])
                targets.append( ('q_bar', r, 0) )
                
        # ru
        for r in range(nu):
            if sp.sympify(Update_ru[r]).is_zero is not True:
                exprs_to_compute.append(Update_ru[r])
                targets.append( ('r_bar', r, 0) )
                
        # 4. CSE
        replacements, reduced_exprs = sp.cse(exprs_to_compute, symbols=sp.numbered_symbols("tmp_ric"))
        
        # 5. Generate C++ Code
        code = "        (void)Vxx;\n        (void)Vx;\n        (void)ms_lin;\n        (void)ms_ric;\n"

        # 5.1 Load Data (Inputs)
        # Vxx
        for r in range(nx):
            for c in range(r, nx):
                code += f"        T P_{r}_{c} = Vxx({r},{c});\n"
        # Vx
        for r in range(nx):
            code += f"        T p_{r} = Vx({r});\n"

        # A (Non-zeros)
        for r in range(nx):
            for c in range(nx):
                if A_sym[r, c] != 0:
                    code += f"        T A_{r}_{c} = ms_lin.A({r},{c});\n"

        # B (Non-zeros)
        for r in range(nx):
            for c in range(nu):
                if B_sym[r, c] != 0:
                    code += f"        T B_{r}_{c} = ms_lin.B({r},{c});\n"

        code += "\n        // CSE Intermediate Variables\n"
        for sym, expr in replacements:
            code += f"        T {sym} = {sp.ccode(expr)};\n"

        code += "\n        // Accumulate Results\n"
        for i, (name, r, c) in enumerate(targets):
            val = reduced_exprs[i]
            code += f"        ms_ric.{name}({r},{c}) += {sp.ccode(val)};\n"

        # 5.2 Fill Lower Triangles (Symmetry)
        code += "\n        // Fill Lower Triangles (Symmetry)\n"
        # Qxx
        for r in range(nx):
            for c in range(r + 1, nx):
                code += f"        ms_ric.Q_bar({c},{r}) = ms_ric.Q_bar({r},{c});\n"
        # Quu
        for r in range(nu):
            for c in range(r + 1, nu):
                code += f"        ms_ric.R_bar({c},{r}) = ms_ric.R_bar({r},{c});\n"

        return code

    def _resolve_integrator_type(self, integrator_type):
        if integrator_type is None:
            integrator_type = "DISCRETE" if self.dynamics_mode == "next" else "RUNGE_KUTTA_4"

        valid_integrators = {
            "EULER_EXPLICIT", "EULER_IMPLICIT", "RUNGE_KUTTA_2",
            "GAUSS_LEGENDRE_2", "RUNGE_KUTTA_4", "GAUSS_LEGENDRE_4", "DISCRETE",
        }
        if integrator_type not in valid_integrators:
            raise ValueError(f"Unknown integrator_type: {integrator_type}")

        if self.dynamics_mode is None:
            missing_dynamics = [s.name for s in self.states]
        else:
            dynamics_map = self.dynamics_rhs if self.dynamics_mode == "dot" else self.next_state_rhs
            missing_dynamics = [s.name for s in self.states if s not in dynamics_map]
        if missing_dynamics:
            names = ", ".join(missing_dynamics)
            raise ValueError(f"Missing dynamics for state(s): {names}")
        if self.dynamics_mode == "dot" and integrator_type == "DISCRETE":
            raise ValueError("DISCRETE integrator requires Next(state) dynamics")
        if self.dynamics_mode == "next" and integrator_type != "DISCRETE":
            raise ValueError("Next(state) dynamics require integrator_type='DISCRETE'")

        return integrator_type

    def _generate_model_constants(self, nx, nu, nc, np_param, integrator_type, row_meta, nc_gen):
        nc_box = nc - nc_gen
        code = (
            f"static const int NX={nx};\n"
            f"    static const int NU={nu};\n"
            f"    static const int NC={nc};\n"
            f"    static const int NC_BOX={nc_box};\n"
            f"    static const int NC_GEN={nc_gen};\n"
            f"    static const int NP={np_param};"
        )

        fingerprint = self._compute_model_fingerprint(integrator_type)
        code += f"\n\n    static constexpr std::uint64_t model_fingerprint = 0x{fingerprint:016x}ull;"

        # Marker: which integrator the fused Riccati kernel was CSE'd against.
        # MiniSolver's constructor reads this (SFINAE-detected) and warns on a
        # mismatched runtime config.integrator. Riccati dispatch then skips the
        # fused kernel because its sparsity pattern is pinned to this integrator.
        code += f"\n\n    static constexpr IntegratorType generated_integrator = IntegratorType::{integrator_type};"

        has_l1 = [False] * nc
        has_l2 = [False] * nc
        for sc in self.soft_constraints:
            idx = sc['index']
            if idx < nc:
                if sc['type'] == 'L1':
                    has_l1[idx] = True
                elif sc['type'] == 'L2':
                    has_l2[idx] = True

        l1_flags = "{" + ", ".join("true" if flag else "false" for flag in has_l1) + "}"
        l2_flags = "{" + ", ".join("true" if flag else "false" for flag in has_l2) + "}"
        any_l1 = "true" if any(has_l1) else "false"
        any_l2 = "true" if any(has_l2) else "false"
        code += "\n\n"
        code += f"    static constexpr std::array<bool, NC> constraint_has_l1 = {l1_flags};\n"
        code += f"    static constexpr std::array<bool, NC> constraint_has_l2 = {l2_flags};\n"
        code += f"    static constexpr bool any_l1_constraints = {any_l1};\n"
        code += f"    static constexpr bool any_l2_constraints = {any_l2};\n"
        if nc == 0:
            code += "    static constexpr std::array<ConstraintRowMeta, 0> constraint_row_meta = {};\n"
        else:
            meta_entries = ",\n        ".join(
                f"ConstraintRowMeta{{ConstraintRowKind::{m['kind']}, {m['index']}, {repr(float(m['coeff']))}}}"
                for m in row_meta
            )
            code += (
                "    static constexpr std::array<ConstraintRowMeta, NC> constraint_row_meta = {{\n"
                f"        {meta_entries}\n"
                "    }};\n"
            )
        return code

    def _generate_soft_constraint_weight_updater(self, loss_type):
        entries = [sc for sc in self.soft_constraints if sc['type'] == loss_type]
        target = "l1_weight" if loss_type == "L1" else "l2_weight"
        function_name = (
            "update_l1_soft_constraint_weights"
            if loss_type == "L1"
            else "update_l2_soft_constraint_weights"
        )

        code = "    template<typename T>\n"
        code += f"    static void {function_name}(StageProblemData<T, NC, NP>& ms_prob) {{\n"
        code += f"        ms_prob.{target}.setZero();\n"
        weight_exprs = [sc['weight'] for sc in entries]
        unpack_code, _ = self._generate_unpack_block(source="prob", expressions=weight_exprs)
        code += unpack_code
        for sc in entries:
            code += f"        ms_prob.{target}({sc['index']}) = {sp.ccode(sc['weight'])};\n"
        code += "    }\n"
        return code

    def _generate_soft_constraint_weights_section(self):
        code = "    // --- Update Soft Constraint Weights ---\n"
        if not self.soft_constraints:
            code += "    template<typename T>\n"
            code += "    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& ms_prob) {\n"
            code += "        (void)ms_prob;\n"
            code += "    }\n"
            return code

        any_l1 = any(sc['type'] == 'L1' for sc in self.soft_constraints)
        any_l2 = any(sc['type'] == 'L2' for sc in self.soft_constraints)
        if any_l1:
            code += self._generate_soft_constraint_weight_updater("L1")
            code += "\n"
        if any_l2:
            code += self._generate_soft_constraint_weight_updater("L2")
            code += "\n"

        code += "    template<typename T>\n"
        code += "    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& ms_prob) {\n"
        if any_l1:
            code += "        update_l1_soft_constraint_weights<T>(ms_prob);\n"
        if any_l2:
            code += "        update_l2_soft_constraint_weights<T>(ms_prob);\n"
        code += "    }\n"
        return code

    def _generate_name_arrays(self):
        code = "static constexpr std::array<const char*, NX> state_names = {\n"
        for s in self.states:
            code += f'        "{s.name}",\n'
        code += "    };\n\n"
        code += "    static constexpr std::array<const char*, NU> control_names = {\n"
        for u in self.controls:
            code += f'        "{u.name}",\n'
        code += "    };\n\n"
        code += "    static constexpr std::array<const char*, NP> param_names = {\n"
        for p in self.parameters:
            code += f'        "{p.name}",\n'
        code += "    };\n"
        return code

    def _generate_continuous_dynamics_body(self, f_cont, nx):
        unpack_code, _ = self._generate_unpack_block(source="args", expressions=f_cont)
        repl_fc, reduced_fc = sp.cse([f_cont], symbols=sp.numbered_symbols("tmp_fc"))
        code = unpack_code
        if repl_fc:
            code += "\n"
            code += self._emit_cse_assignments(repl_fc)
        code += "\n        MSVec<T, NX> xdot;\n"
        for i in range(nx):
            code += f"        xdot({i}) = {sp.ccode(reduced_fc[0][i])};\n"
        code += "        return xdot;\n"
        return code

    def _generate_continuous_dynamics_section(self, f_cont, x_vec, u_vec, nx, nu):
        if self.dynamics_mode != "dot":
            code = "    // Next(state) models are direct discrete maps and do not define\n"
            code += "    // continuous dynamics or continuous Jacobians."
            return code, None, None

        code_dyn_cont = self._generate_continuous_dynamics_body(f_cont, nx)
        code_jac_body, Jx_cont, Ju_cont = self._generate_continuous_jacobian_body(
            f_cont, x_vec, u_vec, nx, nu)

        code = """    // --- Continuous Dynamics ---
    template<typename T>
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
"""
        code += code_dyn_cont
        code += """
    }

    // --- Continuous Dynamics Jacobians (for implicit integrators) ---
    template<typename T>
    static ContinuousJacobians<T, NX, NU> jacobian_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
"""
        code += code_jac_body
        code += "\n    }"
        return code, Jx_cont, Ju_cont

    def _generate_integrate_body(self, x_next_direct, nx):
        if self.dynamics_mode == "dot":
            return """        switch(type) {
            case IntegratorType::EULER_EXPLICIT:
                return x_in + dynamics_continuous(x_in, u_in, p_in) * dt;

            case IntegratorType::RUNGE_KUTTA_2:
            {
               auto k1 = dynamics_continuous(x_in, u_in, p_in);
               auto k2 = dynamics_continuous<T>(x_in + k1 * (0.5 * dt), u_in, p_in);
               return x_in + k2 * dt;
            }

            case IntegratorType::EULER_IMPLICIT:
            case IntegratorType::GAUSS_LEGENDRE_2:
            case IntegratorType::GAUSS_LEGENDRE_4:
                detail::reject_invalid_argument(
                    "Implicit integrators require minisolver::detail::dispatch_integrate");

            case IntegratorType::RUNGE_KUTTA_4:
            {
               auto k1 = dynamics_continuous(x_in, u_in, p_in);
               auto k2 = dynamics_continuous<T>(x_in + k1 * (0.5 * dt), u_in, p_in);
               auto k3 = dynamics_continuous<T>(x_in + k2 * (0.5 * dt), u_in, p_in);
               auto k4 = dynamics_continuous<T>(x_in + k3 * dt, u_in, p_in);
               return x_in + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
            }

            case IntegratorType::DISCRETE:
                detail::reject_invalid_argument(
                    "DISCRETE integrator requires Next(state) dynamics");
        }
        detail::reject_invalid_argument("Unsupported integrator type");
"""

        code = ""
        code += "        if (type != IntegratorType::DISCRETE) {\n"
        code += "            detail::reject_invalid_argument(\"Next(state) dynamics require IntegratorType::DISCRETE\");\n"
        code += "        }\n"
        code += "        (void)dt;\n"
        unpack_code, _ = self._generate_unpack_block(source="args", expressions=x_next_direct)
        repl_fd, reduced_fd = sp.cse([x_next_direct], symbols=sp.numbered_symbols("tmp_fd"))
        code += unpack_code
        if repl_fd:
            code += "\n"
            code += self._emit_cse_assignments(repl_fd)
        code += "\n        MSVec<T, NX> x_next;\n"
        for i in range(nx):
            code += f"        x_next({i}) = {sp.ccode(reduced_fd[0][i])};\n"
        code += "        return x_next;\n"
        return code

    def _build_dynamics_expressions(self):
        if self.dynamics_mode == "dot":
            f_cont_list = [self.dynamics_rhs[s] for s in self.states]
            x_next_direct = None
        else:
            f_cont_list = []
            x_next_direct = sp.Matrix([self.next_state_rhs[s] for s in self.states])
        return sp.Matrix(f_cont_list), x_next_direct

    def _generate_integrator_groups(self, x_vec, u_vec, f_cont, x_next_direct, dt_sym):
        integrators = {}

        if self.dynamics_mode == "dot":
            def get_f_subs(x_in, u_in):
                repl = {self.states[i]: x_in[i] for i in range(len(self.states))}
                repl.update({self.controls[i]: u_in[i] for i in range(len(self.controls))})
                return f_cont.xreplace(repl)

            x_next_euler = x_vec + dt_sym * f_cont
            integrators['EULER_EXPLICIT'] = x_next_euler

            k1_rk2 = f_cont
            k2_rk2 = get_f_subs(x_vec + 0.5*dt_sym*k1_rk2, u_vec)
            x_next_rk2 = x_vec + dt_sym * k2_rk2
            integrators['RUNGE_KUTTA_2'] = x_next_rk2

            k1_rk4 = f_cont
            k2_rk4 = get_f_subs(x_vec + 0.5*dt_sym*k1_rk4, u_vec)
            k3_rk4 = get_f_subs(x_vec + 0.5*dt_sym*k2_rk4, u_vec)
            k4_rk4 = get_f_subs(x_vec + dt_sym*k3_rk4, u_vec)
            x_next_rk4 = x_vec + (dt_sym / 6.0) * (k1_rk4 + 2*k2_rk4 + 2*k3_rk4 + k4_rk4)
            integrators['RUNGE_KUTTA_4'] = x_next_rk4

            return [
                (['EULER_EXPLICIT'], integrators['EULER_EXPLICIT']),
                (['RUNGE_KUTTA_2'], integrators['RUNGE_KUTTA_2']),
                (['RUNGE_KUTTA_4'], integrators['RUNGE_KUTTA_4']),
            ]

        integrators['DISCRETE'] = x_next_direct
        return [(['DISCRETE'], integrators['DISCRETE'])]

    def _generate_dynamics_linearization_dispatch(self, groups, integrator_type, x_vec, u_vec, nx, nu):
        code = ""
        if self.dynamics_mode == "dot":
            code = "        switch(type) {\n"

        target_A_expr = None
        target_B_expr = None
        all_dyn_jac_exprs = []

        for labels, x_next_expr in groups:
            print(f"Generating derivatives for {labels}...")

            A_expr = x_next_expr.jacobian(x_vec)
            B_expr = x_next_expr.jacobian(u_vec)
            all_dyn_jac_exprs.extend([x_next_expr, A_expr, B_expr])

            if integrator_type in labels:
                target_A_expr = A_expr
                target_B_expr = B_expr

            repl_dyn, reduced_dyn = sp.cse(
                [x_next_expr, A_expr, B_expr],
                symbols=sp.numbered_symbols("tmp_d"),
            )

            body_indent = "                " if self.dynamics_mode == "dot" else "        "
            if self.dynamics_mode == "dot":
                for label in labels:
                    code += f"            case IntegratorType::{label}:\n"
                code += "            {\n"
            else:
                code += "        // Direct discrete dynamics Jacobians generated from Next(state) equations.\n"
                code += "        if (type != IntegratorType::DISCRETE) {\n"
                code += "            detail::reject_invalid_argument(\"Next(state) dynamics require IntegratorType::DISCRETE\");\n"
                code += "        }\n"
                code += "        (void)dt;\n"

            code += self._emit_cse_assignments(repl_dyn, indent=body_indent)

            if nx > 0:
                x_next_red = reduced_dyn[0]
                code += f"{body_indent}if constexpr (WriteResidual) {{\n"
                for r in range(nx):
                    val = self._matrix_entry(x_next_red, nx, 1, r, 0)
                    code += f"{body_indent}    ms_out_iter->f_resid({r}) = {sp.ccode(val)};\n"
                code += f"{body_indent}}}\n"

                mat = reduced_dyn[1]
                code += self._emit_clear_block(
                    "ms_lin",
                    ["A"],
                    "Clear dynamics Jacobian A; nonzero entries are assigned below.",
                    indent=body_indent,
                )
                code += self._emit_sparse_packet_assign(
                    "ms_lin", "A", mat, nx, nx, indent=body_indent)

            if nx > 0 and nu > 0:
                mat = reduced_dyn[2]
                code += self._emit_clear_block(
                    "ms_lin",
                    ["B"],
                    "Clear dynamics Jacobian B; nonzero entries are assigned below.",
                    indent=body_indent,
                )
                code += self._emit_sparse_packet_assign(
                    "ms_lin", "B", mat, nx, nu, indent=body_indent)

            if self.dynamics_mode == "dot":
                code += "                return;\n"
                code += "            }\n"

        if self.dynamics_mode == "dot":
            code += "            case IntegratorType::EULER_IMPLICIT:\n"
            code += "            case IntegratorType::GAUSS_LEGENDRE_2:\n"
            code += "            case IntegratorType::GAUSS_LEGENDRE_4:\n"
            code += "                detail::reject_invalid_argument(\"Implicit integrators require minisolver::detail::dispatch_dynamics_linearization\");\n"
            code += "            case IntegratorType::DISCRETE:\n"
            code += "                detail::reject_invalid_argument(\"DISCRETE integrator requires Next(state) dynamics\");\n"
            code += "        }\n"
            code += "        detail::reject_invalid_argument(\"Unsupported integrator type\");"

        header = "        (void)ms_iter;\n        (void)ms_prob;\n        (void)ms_lin;\n        (void)dt;\n"
        unpack_code, _ = self._generate_unpack_block(source="stage", expressions=all_dyn_jac_exprs)
        full_code = header + unpack_code + "\n" + code
        return full_code, target_A_expr, target_B_expr

    def _generate_continuous_jacobian_body(self, f_cont, x_vec, u_vec, nx, nu):
        print("Generating continuous Jacobians for implicit integrators...")
        Jx_cont = f_cont.jacobian(x_vec)
        Ju_cont = f_cont.jacobian(u_vec)

        repl_jac, reduced_jac = sp.cse(
            [Jx_cont, Ju_cont],
            symbols=sp.numbered_symbols("tmp_jc"))

        jac_exprs = [Jx_cont, Ju_cont]
        code, _ = self._generate_unpack_block(source="args", expressions=jac_exprs)
        code += "\n        ContinuousJacobians<T, NX, NU> jac;\n"
        code += self._emit_cse_assignments(repl_jac)
        code += self._emit_clear_block(
            "jac",
            ["Jx", "Ju"],
            "Clear continuous Jacobian packets; nonzero entries are assigned below.",
        )

        code += "\n        // Jx = df/dx\n"
        code += self._emit_sparse_packet_assign("jac", "Jx", reduced_jac[0], nx, nx)
        code += "\n        // Ju = df/du\n"
        code += self._emit_sparse_packet_assign("jac", "Ju", reduced_jac[1], nx, nu)
        code += "\n        return jac;\n"

        return code, Jx_cont, Ju_cont

    def _render_model_header(self, replacements, code_fused_riccati):
        template_path = os.path.join(os.path.dirname(__file__), "templates", "model.h.in")
        with open(template_path, 'r') as f:
            content = f.read()

        for marker, code in replacements.items():
            content = content.replace(f"{{{{{marker}}}}}", code)

        if self.use_fused_riccati:
            content = content.replace("{{FUSED_RICCATI_STEP_BODY}}", code_fused_riccati)
            content = re.sub(r"// \[\[SPARSE_KERNELS_START\]\]", "", content)
            content = re.sub(r"// \[\[SPARSE_KERNELS_END\]\]", "", content)
        else:
            content = re.sub(
                r"// \[\[SPARSE_KERNELS_START\]\].*?// \[\[SPARSE_KERNELS_END\]\]",
                "",
                content,
                flags=re.DOTALL,
            )

        return "\n".join(line.rstrip() for line in content.splitlines()) + "\n"

    def _warn_terminal_control_projection(self, r_grad, D_expr, nu, nc):
        if nu <= 0:
            return

        u_used_in_cost = any(not sp.sympify(r_grad[i]).is_zero for i in range(nu))
        u_used_in_con = False
        if nc > 0:
            for r in range(nc):
                for c in range(nu):
                    if not sp.sympify(D_expr[r, c]).is_zero:
                        u_used_in_con = True
                        break
                if u_used_in_con:
                    break

        if u_used_in_cost:
            print(f"WARNING: cost depends on u. Terminal stage (k=N) has no "
                  f"control decision; terminal cost will project controls to 0.")
        if u_used_in_con:
            print(f"WARNING: constraints depend on u. Terminal stage (k=N) has "
                  f"no control decision; terminal constraints will project controls to 0.")

    def _write_generated_header(self, output_dir, content):
        file_name = "car_model.h"
        if self.name != "CarModel":
            file_name = f"{self.name.lower()}.h"

        output_path = os.path.join(output_dir, file_name)
        os.makedirs(output_dir, exist_ok=True)

        print(f"Generating {output_path}...")
        with open(output_path, 'w') as f:
            f.write(content)

    def generate(self, output_dir="include/model", use_fused_riccati=True, integrator_type=None):
        integrator_type = self._resolve_integrator_type(integrator_type)

        # 1. Vectorize
        x_vec = sp.Matrix(self.states)
        u_vec = sp.Matrix(self.controls)

        nx = len(self.states)
        nu = len(self.controls)
        np_param = len(self.parameters)
        nc = len(self.constraints)

        if use_fused_riccati and (nx <= 4):
             print(f"Note: Dimension NX={nx} is small. Fused Riccati might not be necessary, but enabling as requested.")

        self.use_fused_riccati = use_fused_riccati

        # 2. Dynamics
        dt_sym = sp.symbols('dt')
        f_cont, x_next_direct = self._build_dynamics_expressions()
        groups = self._generate_integrator_groups(
            x_vec, u_vec, f_cont, x_next_direct, dt_sym)
        code_eval_dyn_lin, target_A_expr, target_B_expr = (
            self._generate_dynamics_linearization_dispatch(
                groups, integrator_type, x_vec, u_vec, nx, nu)
        )
        code_continuous_section, Jx_cont, Ju_cont = self._generate_continuous_dynamics_section(
            f_cont, x_vec, u_vec, nx, nu)

        # 3. Values & Linearizations for Cost & Constraints
        print("Optimizing expressions (CSE)...")
        g_vec = sp.Matrix(self.constraints) if nc > 0 else sp.Matrix.zeros(0, 1)
        D_expr = g_vec.jacobian(u_vec) if nc > 0 else sp.Matrix.zeros(0, nu)
        row_meta, general_indices = self._classify_constraint_rows(x_vec, u_vec)
        nc_gen = len(general_indices)

        code_constants = self._generate_model_constants(
            nx, nu, nc, np_param, integrator_type, row_meta, nc_gen)
        code_names = self._generate_name_arrays()
        code_integrate = self._generate_integrate_body(x_next_direct, nx)
        code_update_soft_weights = self._generate_soft_constraint_weights_section()

        code_eval_stage_values = self._generate_values_body(terminal=False)
        code_eval_terminal_values = self._generate_values_body(terminal=True)
        code_compute_soc_con = self._generate_soc_constraints_body()

        code_eval_stage_lin, r_grad = self._generate_linearization_section(
            x_vec, u_vec, general_indices, terminal=False)
        code_eval_terminal_lin, _ = self._generate_linearization_section(
            x_vec, u_vec, general_indices, terminal=True)

        # 4. Generate Fused Riccati Kernel
        code_fused_riccati = ""
        if self.use_fused_riccati:
            implicit_integrators = {'EULER_IMPLICIT', 'GAUSS_LEGENDRE_2', 'GAUSS_LEGENDRE_4'}
            if integrator_type in implicit_integrators:
                try:
                    A_pattern, B_pattern = self._generate_implicit_riccati_patterns(
                        integrator_type, Jx_cont, Ju_cont, nx, nu)
                    code_fused_riccati = self._generate_riccati_step_from_patterns(
                        A_pattern, B_pattern, nx, nu, label=f"{integrator_type} Sparse")
                except Exception as e:
                    print(f"Warning: Failed to generate implicit sparse Riccati kernel: {e}")
            elif target_A_expr is not None:
                try:
                    code_fused_riccati = self._generate_fused_riccati_step(
                        target_A_expr, target_B_expr, nx, nu)
                except Exception as e:
                    print(f"Warning: Failed to generate fused kernel: {e}")
            else:
                print(f"Warning: Integrator type '{integrator_type}' not found in generated groups. Fused Riccati Kernel will be empty.")

        # 5. Read Template & Replace
        content = self._render_model_header({
            "MODEL_NAME": self.name,
            "CONSTANTS": code_constants,
            "NAME_ARRAYS": code_names,
            "CONTINUOUS_DYNAMICS_SECTION": code_continuous_section,
            "INTEGRATE_BODY": code_integrate,
            "UPDATE_SOFT_CONSTRAINT_WEIGHTS_SECTION": code_update_soft_weights,
            "EVAL_STAGE_VALUES_BODY": code_eval_stage_values,
            "EVAL_TERMINAL_VALUES_BODY": code_eval_terminal_values,
            "COMPUTE_SOC_CONSTRAINTS_BODY": code_compute_soc_con,
            "EVAL_DYNAMICS_LINEARIZATION_BODY": code_eval_dyn_lin,
            "EVAL_STAGE_LINEARIZATION_SECTION": code_eval_stage_lin,
            "EVAL_TERMINAL_LINEARIZATION_SECTION": code_eval_terminal_lin,
        }, code_fused_riccati)

        terminal_D_expr = sp.zeros(nc, nu)
        if nc > 0:
            for r in range(nc):
                if self.constraint_include_terminal[r]:
                    for c in range(nu):
                        terminal_D_expr[r, c] = D_expr[r, c]
        self._warn_terminal_control_projection(r_grad, terminal_D_expr, nu, nc)

        # 6. Write Output
        self._write_generated_header(output_dir, content)
