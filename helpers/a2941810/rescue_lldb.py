"""lldb helper: has the attached Python run a file at its next safe point. In lldb: command script import rescue_lldb.py, then: runfile PATH"""
import lldb


def runfile(debugger, command, result, internal):
    target = debugger.GetSelectedTarget()
    process = target.GetProcess()
    frame, error = process.GetSelectedThread().GetFrameAtIndex(0), lldb.SBError()

    def at(name):
        for context in target.FindFunctions(name):
            address = context.GetSymbol().GetStartAddress().GetLoadAddress(target)
            print(name, context.GetModule().GetFileSpec().GetFilename(), hex(address))
            if address != lldb.LLDB_INVALID_ADDRESS:
                return address
    add, run = at('Py_AddPendingCall'), at('PyRun_SimpleString')
    text = ("exec(open('%s').read())" % command.strip()).encode() + b'\0'
    place = process.AllocateMemory(len(text), lldb.ePermissionsReadable | lldb.ePermissionsWritable, error)
    process.WriteMemory(place, text, error)
    print('text', hex(place), error)
    options = lldb.SBExpressionOptions()
    options.SetLanguage(lldb.eLanguageTypeC_plus_plus)
    value = frame.EvaluateExpression('((int(*)(unsigned long long, unsigned long long))%dULL)(%dULL, %dULL)' % (add, run, place), options)
    print('ADDED', value.GetValue(), value.GetError())


def __lldb_init_module(debugger, internal):
    debugger.HandleCommand('command script add -f rescue_lldb.runfile runfile')
