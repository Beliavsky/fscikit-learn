module forest_oob_snapshot
 use sklearn,only:dp,random_forest_classifier,extra_trees_classifier
 use sklearn_legacy_rng,only:legacy_random_state
 use iso_c_binding,only:c_funptr
 use iso_fortran_env,only:int8
 use,intrinsic::ieee_exceptions,only:ieee_all,ieee_set_halting_mode
 implicit none
 class(random_forest_classifier),allocatable::model
 type(legacy_random_state),target::rng,other
 integer::output
 logical::failed=.true.
 interface
  subroutine register_snapshot(callback)bind(C,name='fsk_forest_register_error_snapshot')
   import c_funptr
   type(c_funptr),value::callback
  end subroutine
 end interface
contains
 subroutine snapshot()bind(C)
  integer::i,j,nt,depth,leaves
  character(32)::key
  call ieee_set_halting_mode(ieee_all,.false.)
  nt=0;if(allocated(model%estimators_))nt=size(model%estimators_)
  call vector('failed',[merge(1._dp,0._dp,failed)])
  call vector('meta',real([model%n_features_in_,model%n_outputs_,nt],dp))
  if(allocated(model%n_classes_multi_))then
   call vector('classes_width',real(model%n_classes_multi_,dp))
  else
   call vector('classes_width',[real(dp)::])
  end if
  if(nt>0)then
   call vector('seeds',real(model%estimators_%random_state,dp))
   do i=1,nt
    write(key,'(a,i0)')'tree',i
    j=model%estimators_(i)%node_count_;depth=-1;leaves=-1
    if(allocated(model%estimators_(i)%nodes_).and.j>0)then
      depth=maxval(model%estimators_(i)%nodes_(:j)%depth)
      leaves=count(model%estimators_(i)%nodes_(:j)%left==0)
    end if
    call vector(trim(key),real([j,depth,leaves,model%estimators_(i)%n_outputs_],dp))
    if(allocated(model%estimators_(i)%n_classes_))then
      call vector(trim(key)//'_classes',real(model%estimators_(i)%n_classes_,dp))
    else
      call vector(trim(key)//'_classes',[real(dp)::])
    end if
   end do
  else
   call vector('seeds',[real(dp)::])
  end if
  if(allocated(model%oob_decision_function_))then
   call vector('cache',[1._dp]);call vector('oob_score',[model%oob_score_])
   call matrix('oob1',model%oob_decision_function_);call vector('oob_counts',real(model%oob_counts_,dp))
  else if(allocated(model%oob_decision_function_multi_))then
   call vector('cache',[1._dp]);call vector('oob_score',[model%oob_score_])
   do i=1,size(model%oob_decision_function_multi_)
    write(key,'(a,i0)')'oob',i;call matrix(trim(key),model%oob_decision_function_multi_(i)%values)
   end do
   call vector('oob_counts',real(model%oob_counts_,dp))
  else
   call vector('cache',[0._dp]);call vector('oob_score',[real(dp)::]);call vector('oob_counts',[real(dp)::])
  end if
  call raw_state('rng_bytes',rng);call raw_state('other_bytes',other)
  flush(output);close(output)
 end subroutine
 subroutine raw_state(name,state)
  character(*),intent(in)::name
  type(legacy_random_state),intent(in)::state
  integer(int8)::bytes(storage_size(state)/8)
  write(output,'(a,1x,*(i0,1x))')name,transfer(state,bytes,size(bytes))
 end subroutine
 subroutine vector(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:)
  write(output,'(a,1x,*(es25.17e3,1x))')name,values
 end subroutine
 subroutine matrix(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:,:)
  call vector(name,reshape(transpose(values),[size(values)]))
 end subroutine
end module
program reference_forest_oob_order
 use forest_oob_snapshot
 use sklearn,only:csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:seed_legacy_uint32
 use iso_c_binding,only:c_funloc
 use iso_fortran_env,only:int64
 implicit none
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state),pointer::chosen
 integer::input,n,p,kind,storage,target_kind,phase,cache,selected,i
 integer(int64)::seed64
 integer,allocatable::base_y(:,:),bad_y(:,:)
 real(dp),allocatable::x(:,:),weights(:)
 real(dp)::discard
 character(512)::path
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)n,p,kind,storage,target_kind,phase,cache,selected,seed64
 allocate(x(n,p),weights(n),base_y(n,2),bad_y(n,2))
 do i=1,n
  read(input,*)x(i,:),weights(i),base_y(i,:),bad_y(i,:)
 end do
 close(input);a=csr_from_dense(x);c=csc_from_csr(a)
 if(kind==0)then
  allocate(random_forest_classifier::model)
 else
  allocate(extra_trees_classifier::model)
 end if
 model%random_state=-1;model%max_depth=4;call model%set_bootstrap(.true.)
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(btest(cache,0))discard=rng%normal()
 if(btest(cache,1))discard=other%normal()
 call register_snapshot(c_funloc(snapshot))
 if(phase==-1)call require(.false.,'intentional forest snapshot probe')
 if(phase>0)then
  model%n_estimators=3;model%oob_score=phase==2.or.phase==3
  call fit_form(base_y,rng)
  model%warm_start=.true.
 end if
 model%n_estimators=5
 if(phase==3.or.phase==4)model%n_estimators=3
 model%oob_score=.true.;chosen=>rng;if(selected==2)chosen=>other
 call fit_form(bad_y,chosen)
 failed=.false.;call snapshot()
contains
 subroutine fit_form(y,state)
  integer,intent(in)::y(:,:)
  type(legacy_random_state),target,intent(inout)::state
  select case(storage)
  case(0);call model%fit(x,y,weights,random_state=state)
  case(1);call model%fit(a,y,weights,random_state=state)
  case(2);call model%fit(c,y,weights,random_state=state)
  end select
 end subroutine
end program
