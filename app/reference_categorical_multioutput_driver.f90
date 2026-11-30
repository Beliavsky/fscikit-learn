program reference_categorical_multioutput_driver
 use sklearn_common,only:dp,unique_labels
 use sklearn_naive_bayes,only:categorical_nb
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multioutput_probability,label_set
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(categorical_nb)::base
 type(multi_output_classifier)::model
 type(classifier_chain)::chain
 type(label_set),allocatable::classes(:),declared(:)
 type(multioutput_probability),allocatable::prob(:)
 real(dp),allocatable::x(:,:),query(:,:),weights(:),w(:),row(:),chunk(:,:)
 integer,allocatable::y(:,:)
 integer::op,warm,weighted,config,cmode,response,n,p,q,i,j,lo,hi,width
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_i2,emit_r0
 end interface
 read(*,*)op,warm,weighted,config,cmode,response,n,p,q
 allocate(x(n,p),query(7,p),y(n,q))
 do i=1,n;call bits(row,p);x(i,:)=row;end do
 do i=1,7;call bits(row,p);query(i,:)=row;end do
 do j=1,q;read(*,*)y(:,j);end do
 if(weighted/=0)call bits(weights,n)
 base%alpha=.4_dp;base%min_categories=5
 select case(config)
 case(1);base%class_prior=[.3_dp,.7_dp]
 case(2);base%fit_prior=.false.
 case(3);base%alpha=0
 case(4);base%alpha=0;base%force_alpha=.false.
 case(5);base%min_categories=0;base%min_categories_per_feature=[(j+2,j=1,p)]
 case(6);base%class_prior=[0._dp,0._dp]
 case(7);base%alpha=1.e-12_dp
 case(8);base%min_categories=0
 end select
 allocate(classes(q))
 do j=1,q
  classes(j)%values=unique_labels(y(:,j))
  if(cmode==5)classes(j)%values=[-10]
  if(cmode==6)classes(j)%values=[-10,20,30]
 end do
 if(warm/=0)call base%fit(x,y(:,1))
 if(op>=10)then
  if(op==14.or.op==15.or.op==19)chain%cv=3
  if(op==11)chain%chain_method='decision_function'
  if(op==12.or.op==15)chain%chain_method='predict_proba'
  if(op==13)chain%chain_methods=[character(20)::'decision_function','predict_proba','predict']
  if(op==16)then
   chain%random_order=.true.;chain%random_state=42
  end if
  if(op==17)chain%order=[(j,j=q,1,-1)]
  if(op==18.or.op==19)chain%chain_method='predict_log_proba'
  call chain%fit(x,y,base,weights)
  call emit([chain%n_features_in_,chain%n_outputs_]);call emit(chain%order_-1)
  do j=1,size(chain%classes_);call emit(chain%classes_(j)%values);end do
  call emit(chain%predict(query));call emit(chain%score(x,y));call emit(chain%predict_proba(query))
  if(response==1)call emit(chain%decision_function(query))
  do j=1,size(chain%estimators_);call state(chain%estimators_(j)%estimator_);end do
 else
  if(op==0.or.op==2.or.op==4)then
   call model%fit(x,y,base,weights);call snapshot(q)
   if(op==4)then
    call model%fit(x,y,base,weights);call snapshot(q)
   end if
  end if
  if(op==1.or.op==2.or.op==3.or.op==5.or.op==6)then
   do i=1,3
    lo=1+(i-1)*n/3;hi=i*n/3;width=q
    if(op==5.and.i>1)width=q-1
    if(op==6.and.i==1)width=q-1
    if(allocated(w))deallocate(w)
    if(allocated(weights))w=weights(lo:hi)
    if(allocated(declared))deallocate(declared)
    if(cmode/=1)then
     declared=classes
     if(cmode==2.or.(cmode==3.and.i>1))then
      do j=1,q;declared(j)%values=declared(j)%values+100;end do
     end if
     if(cmode==4)declared=declared(:q-1)
    end if
    chunk=x(lo:hi,:)
    if(response==2.and.i>1)chunk=chunk(:,:p-1)
    call model%partial_fit(chunk,y(lo:hi,:width),estimator=base,classes=declared,sample_weight=w)
    call snapshot(width)
   end do
   if(op==3)then
    call model%fit(x,y,base,weights);call snapshot(q)
   end if
  end if
 end if
 call emit([merge(1,0,allocated(base%classes_))])
 if(warm/=0)call state(base)
 call emit(y);call emit(x)
contains
 subroutine snapshot(width)
  integer,intent(in)::width
  integer::k
  call emit([model%n_features_in_,model%n_outputs_,merge(1,0,allocated(model%classes_))])
  if(allocated(model%classes_))then
   do k=1,size(model%classes_);call emit(model%classes_(k)%values);end do
  end if
  call emit(model%predict(query));call emit(model%score(x,y(:,:width)))
  prob=model%predict_proba(query)
  do k=1,size(prob);call emit(prob(k)%classes);call emit(prob(k)%values);end do
  do k=1,size(model%estimators_);call state(model%estimators_(k)%estimator_);end do
 end subroutine
 subroutine state(child)
  class(*),intent(in)::child
  integer::k
  select type(child)
  type is(categorical_nb)
   call emit([child%n_features_in_,size(child%classes_)]);call emit(child%classes_);call emit(child%n_categories_)
   call emit(child%class_count_);call emit(child%class_log_prior_)
   call emit([(size(child%category_count_(k)%values,2),k=1,child%n_features_in_)])
   do k=1,child%n_features_in_
    call emit(child%category_count_(k)%values);call emit(child%feature_log_prob_(k)%values)
   end do
  end select
 end subroutine
 subroutine bits(values,n)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::n
  integer(int64)::raw(n)
  read(*,*)raw;values=transfer(raw,[0._dp],n)
 end subroutine
 subroutine emit_r1(values)
  real(dp),intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_r2(values)
  real(dp),intent(in)::values(:,:)
  write(*,*)values
 end subroutine
 subroutine emit_i1(values)
  integer,intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_i2(values)
  integer,intent(in)::values(:,:)
  write(*,*)values
 end subroutine
 subroutine emit_r0(value)
  real(dp),intent(in)::value
  write(*,*)value
 end subroutine
end program
