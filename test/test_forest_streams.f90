program test_forest_streams
 use sklearn,only:dp,random_forest_classifier,extra_trees_classifier,random_forest_regressor,extra_trees_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 class(random_forest_classifier),allocatable::fc
 class(random_forest_regressor),allocatable::fr
 type(random_forest_regressor)::legacy
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state)::r,s
 real(dp)::x(31,3),y(31,2),fit_weight(31),discard,left,right
 integer::yc(31,2),mode,q,storage,phase,i,draw
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)]
  y(i,:)=[real(i,dp),real(mod(i,5),dp)+.5_dp];yc(i,:)=[mod(i,3),mod(i,2)]
 end do
 fit_weight=1;a=csr_from_dense(x);c=csc_from_csr(a)
 do mode=0,3
  select case(mode)
  case(0);allocate(random_forest_classifier::fc)
  case(1);allocate(extra_trees_classifier::fc)
  case(2);allocate(random_forest_regressor::fr)
  case(3);allocate(extra_trees_regressor::fr)
  end select
  do q=1,2
   do storage=0,2
    call r%seed(42);discard=r%normal();s=r
    do phase=1,3
     if(allocated(fc))then
      fc%random_state=-1;fc%max_depth=3;fc%n_estimators=3;fc%warm_start=phase>1
      if(phase==3)fc%n_estimators=5
      call train_classifier(r)
     else
      fr%random_state=-1;fr%max_depth=3;fr%n_estimators=3;fr%warm_start=phase>1
      if(phase==3)fr%n_estimators=5
      call train_regressor(r)
     end if
     if(phase/=2)then
      do i=1,merge(3,5,phase==1)
       draw=s%integer_index(2147483647)
      end do
     end if
     left=r%normal();right=s%normal();call require(left==right,'all 24 forest fit forms preserve seed/cache counts')
    end do
   end do
  end do
  if(allocated(fc))deallocate(fc)
  if(allocated(fr))deallocate(fr)
 end do
 allocate(random_forest_regressor::fr);q=2;storage=0
 fr%random_state=-1;fr%n_estimators=3;fr%max_depth=3
 legacy%random_state=-1;legacy%n_estimators=3;legacy%max_depth=3
 call r%seed(7);s=r;call train_regressor(r);call legacy%fit_with_rng(x,y,s,fit_weight)
 call require(all(fr%predict_multi(x)==legacy%predict_multi(x)),'public fit agrees with legacy regressor stream hook')
 left=r%normal();right=s%normal();call require(left==right,'legacy regressor stream hook continuity')
 print *,'Forest borrowed streams across 24 fit forms: PASS'
contains
 subroutine train_classifier(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(q==1)then
    call fc%fit(x,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(x,yc,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(q==1)then
    call fc%fit(a,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(a,yc,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(q==1)then
    call fc%fit(c,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(c,yc,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
 subroutine train_regressor(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(q==1)then
    call fr%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(x,y,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(q==1)then
    call fr%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(a,y,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(q==1)then
    call fr%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(c,y,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
end program
