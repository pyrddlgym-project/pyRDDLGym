import unittest

from pyRDDLGym.core.compiler.model import RDDLLiftedModel
from pyRDDLGym.core.debug.decompiler import RDDLDecompiler
from pyRDDLGym.core.parser.parser import RDDLParser
from pyRDDLGym.core.simulator import RDDLSimulator


DOMAIN = '''
domain enum_values {
    types {
        color : { @red, @blue, @true, @false, @domain, @True, @1 };
        item : object;
    };
    pvariables {
        s : { state-fluent, color, default = @red };
        sp(item) : { state-fluent, color, default = @red };
        n : { non-fluent, color, default = @red };
        np(item) : { non-fluent, color, default = @red };
        flag : { state-fluent, bool, default = false };
        count : { state-fluent, int, default = 0 };
        amount : { non-fluent, real, default = 0.0 };
        location : { state-fluent, item };
    };
    cpfs { s' = s; sp'(?i) = sp(?i); flag' = flag;
           count' = count; location' = location; };
    reward = 0;
}
'''
INSTANCE = '''
non-fluents values_nf {
    domain = enum_values;
    objects { item : { i }; };
    non-fluents { n = @VALUE; np(i) = @VALUE; amount = -0.5; };
}
instance values_inst {
    domain = enum_values;
    non-fluents = values_nf;
    init-state { s = @VALUE; sp(i) = @VALUE;
                 flag = true; count = 3; location = i; };
    max-nondef-actions = 0;
    horizon = 2;
    discount = 1.0;
}
'''


class TestDecompiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = RDDLParser()
        cls.parser.build(write_tables=False, debug=False)

    def make_model(self, text):
        return RDDLLiftedModel(self.parser.parse(text))

    def test_enum_instance_assignments_round_trip(self):
        decompiler = RDDLDecompiler()
        for value in ('blue', 'true', 'false', 'domain', 'True', '1'):
            with self.subTest(value=value):
                original = self.make_model(DOMAIN + INSTANCE.replace('VALUE', value))
                instance = decompiler.decompile_instance(original)
                for name in ('s', 'sp(i)', 'n', 'np(i)'):
                    self.assertIn(f'{name} = @{value};', instance)
                rebuilt = self.make_model(DOMAIN + instance)
                self.assertEqual(original.non_fluents, rebuilt.non_fluents)
                self.assertEqual(RDDLSimulator(original).reset(),
                                 RDDLSimulator(rebuilt).reset())

    def test_non_enum_instance_values_are_unchanged(self):
        original = self.make_model(DOMAIN + INSTANCE.replace('VALUE', 'blue'))
        instance = RDDLDecompiler().decompile_instance(original)
        for assignment in ('flag = true;', 'count = 3;',
                           'amount = -0.5;', 'location = i;'):
            self.assertIn(assignment, instance)
        rebuilt = self.make_model(DOMAIN + instance)
        self.assertEqual(original.non_fluents, rebuilt.non_fluents)
        self.assertEqual(RDDLSimulator(original).reset(),
                         RDDLSimulator(rebuilt).reset())


if __name__ == '__main__':
    unittest.main()
