program test_sparse_multioutput
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_multioutput,only:multi_output_regressor,multi_output_classifier,multioutput_probability,label_set
  use sklearn_linear_model,only:linear_regression,ridge,passive_aggressive_regressor, &
    passive_aggressive_classifier,perceptron
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb,gaussian_nb
  use sklearn_neighbors,only:kneighbors_regressor
  use sklearn_neural_network,only:mlp_regressor,mlp_classifier
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  implicit none
  type(multi_output_regressor)::reg
  type(multi_output_classifier)::clf
  type(linear_regression)::ols
  type(ridge)::rr
  type(sgd_regressor)::sr,headr
  type(sgd_classifier)::sc,headc
  type(passive_aggressive_regressor)::par
  type(passive_aggressive_classifier)::pac
  type(perceptron)::perc
  type(multinomial_nb)::mn
  type(bernoulli_nb)::bn
  type(complement_nb)::cn
  type(mlp_regressor)::mr
  type(mlp_classifier)::mc
  type(gaussian_nb)::unsupported_clf
  type(kneighbors_regressor)::unsupported_reg
  character(40)::scenario
  type(csr_matrix)::x,q,stored,raw
  type(label_set)::classes(2)
  type(multioutput_probability),allocatable::prob(:)
  real(dp)::a(12,3),y(12,2),weights(12)
  real(dp),allocatable::prediction(:,:),expected(:),before(:),beforec(:,:)
  integer::cy(12,2),i,j,k,ptr(13),indices(84)
  real(dp)::data(84)
  integer,allocatable::labels(:,:),expected_labels(:)
  do i=1,12
    a(i,:)=[real(mod(i,4),dp),real(mod(i,3),dp),real(mod(i,2),dp)]
    y(i,:)=[2*a(i,1)-a(i,2)+1,a(i,1)+3*a(i,3)-2]
    cy(i,:)=[merge(-7,11,mod(i,2)==0),mod(i,3)*4]
    weights(i)=real(mod(i,5),dp)/3
  end do
  x=csr_from_dense(a);q=x;stored=x
  call get_command_argument(1,scenario)
  select case(trim(scenario))
  case('unsupported_reg')
    call reg%fit(x,y,unsupported_reg)
  case('unsupported_clf')
    call clf%fit(x,cy,unsupported_clf)
  case('weighted_pa')
    call reg%fit(x,y,par,weights)
  case('weighted_mlp')
    call clf%fit(x,cy,mc,weights)
  case('target_length')
    call reg%fit(x,y(:11,:),ols)
  case('features')
    call reg%fit(x,y,ols);q%n_cols=4;prediction=reg%predict(q)
  case('add_targets')
    call reg%partial_fit(x,y(:,:1),sr);call reg%partial_fit(x,y)
  end select
  call require(len_trim(scenario)==0,'sparse multioutput guard was not reached')
  ! Descending duplicate coordinates and explicit zeros are legal CSR input.
  k=1
  do i=1,12
    ptr(i)=k
    do j=3,1,-1
      indices(k:k+1)=j;data(k:k+1)=[.25_dp*a(i,j),.75_dp*a(i,j)];k=k+2
    end do
    indices(k)=1;data(k)=0;k=k+1
  end do
  ptr(13)=k;raw=csr_from_arrays(12,3,ptr,indices,data)
  call check_reg(ols,.true.);rr%alpha=.7_dp;call check_reg(rr,.true.)
  sr%shuffle=.false.;sr%max_iter=4;sr%tol=-1;sr%learning_rate='constant';sr%eta0=.02_dp
  sr%average=3;call check_reg(sr,.true.)
  par%shuffle=.false.;par%max_iter=4;par%tol=-1;call check_reg(par,.false.)
  mr%hidden_layer_sizes=[4];mr%max_iter=3;mr%shuffle=.false.;call check_reg(mr,.false.)
  call check_clf(mn,.true.,.true.);call check_clf(bn,.true.,.true.);call check_clf(cn,.true.,.true.)
  sc%loss='log_loss';sc%shuffle=.false.;sc%max_iter=4;sc%tol=-1
  sc%learning_rate='constant';sc%eta0=.02_dp;sc%average=3
  call check_clf(sc,.true.,.true.)
  perc%shuffle=.false.;perc%max_iter=4;perc%tol=-1;call check_clf(perc,.true.,.false.)
  pac%shuffle=.false.;pac%max_iter=4;pac%tol=-1;call check_clf(pac,.false.,.false.)
  mc%hidden_layer_sizes=[4];mc%max_iter=3;mc%shuffle=.false.;call check_clf(mc,.false.,.true.)
  ! A pretrained prototype is cloned with fresh counters on initial partial_fit.
  call sr%fit(x,y(:,1));before=sr%coef_;reg=multi_output_regressor()
  call reg%partial_fit(raw,y,sr,sample_weight=weights)
  headr=sgd_regressor();headr%shuffle=sr%shuffle;headr%learning_rate=sr%learning_rate
  headr%eta0=sr%eta0;headr%average=sr%average
  call headr%partial_fit(raw,y(:,1),weights)
  prediction=reg%predict(q);expected=headr%predict(q)
  call require(maxval(abs(prediction(:,1)-expected))<1.e-13_dp,'CSR streaming regression fresh clone')
  call require(all(sr%coef_==before),'streaming does not mutate regression prototype')
  call reg%partial_fit(x,y(:,:1),sample_weight=weights)
  call require(reg%n_outputs_==1,'CSR regression streaming target shrink')
  classes(1)%values=[11,-7];classes(2)%values=[8,0,4]
  call sc%fit(x,cy(:,1));beforec=sc%coef_;clf=multi_output_classifier()
  call clf%partial_fit(raw,cy,sc,classes,sample_weight=weights)
  headc=sgd_classifier();headc%loss=sc%loss;headc%shuffle=sc%shuffle
  headc%learning_rate=sc%learning_rate;headc%eta0=sc%eta0;headc%average=sc%average
  call headc%partial_fit(raw,cy(:,1),classes(1)%values,weights)
  labels=clf%predict(q);expected_labels=headc%predict(q)
  call require(all(labels(:,1)==expected_labels),'CSR streaming classifier fresh clone')
  call require(.not.allocated(clf%classes_),'partial-only source classes metadata absent')
  call require(all(sc%coef_==beforec),'streaming does not mutate classifier prototype')
  call clf%partial_fit(x,cy(:,:1),sample_weight=weights)
  call require(clf%n_outputs_==1,'CSR classifier streaming target shrink')
  call require(all(x%data==stored%data).and.all(x%indices==stored%indices).and. &
    all(x%indptr==stored%indptr),'canonical CSR input preserved')
  call require(all(raw%data==data).and.all(raw%indices==indices).and.all(raw%indptr==ptr), &
    'raw CSR input preserved')
  print *,'CSR independent multioutput: PASS'
contains
  subroutine check_reg(base,weighted)
    class(*),intent(in)::base
    logical,intent(in)::weighted
    class(*),allocatable::head
    integer::output,layout
    do layout=0,1
      if(layout==0)then
        x=stored
      else
        x=raw
      end if
      if(weighted)then
        call reg%fit(x,y,base,weights)
      else
        call reg%fit(x,y,base)
      end if
      prediction=reg%predict(q)
      do output=1,2
        allocate(head,source=base)
        select type(head)
        type is(linear_regression)
          call head%fit(x,y(:,output),weights);expected=head%predict(q)
        type is(ridge)
          call head%fit(x,y(:,output),weights);expected=head%predict(q)
        type is(sgd_regressor)
          call head%fit(x,y(:,output),weights);expected=head%predict(q)
        type is(passive_aggressive_regressor)
          call head%fit(x,y(:,output));expected=head%predict(q)
        type is(mlp_regressor)
          call head%fit(x,y(:,output));expected=head%predict(q)
        end select
        call require(maxval(abs(prediction(:,output)-expected))<1.e-12_dp,'independent CSR regressor head')
        deallocate(head)
      end do
      call require(reg%n_features_in_==3.and.reg%n_outputs_==2,'CSR regression metadata')
      call require(abs(reg%score(q,prediction)-1)<1.e-14_dp,'CSR regression score')
    end do
    x=stored
  end subroutine
  subroutine check_clf(base,weighted,probability)
    class(*),intent(in)::base
    logical,intent(in)::weighted,probability
    class(*),allocatable::head
    real(dp),allocatable::expected_prob(:,:)
    integer::output,layout,row,column
    do layout=0,1
      if(layout==0)then
        x=stored
      else
        x=raw
      end if
      if(weighted)then
        call clf%fit(x,cy,base,weights)
      else
        call clf%fit(x,cy,base)
      end if
      labels=clf%predict(q)
      do output=1,2
        allocate(head,source=base)
        select type(head)
        class is(multinomial_nb)
          call head%fit(x,cy(:,output),weights);expected_labels=head%predict(q)
        type is(sgd_classifier)
          call head%fit(x,cy(:,output),weights);expected_labels=head%predict(q)
        type is(perceptron)
          call head%fit(x,cy(:,output),weights);expected_labels=head%predict(q)
        type is(passive_aggressive_classifier)
          call head%fit(x,cy(:,output));expected_labels=head%predict(q)
        type is(mlp_classifier)
          call head%fit(x,cy(:,output));expected_labels=head%predict(q)
        end select
        call require(all(labels(:,output)==expected_labels),'independent CSR classifier head')
        if(probability)then
          select type(head)
          class is(multinomial_nb)
            expected_prob=head%predict_proba(q)
          type is(sgd_classifier)
            expected_prob=head%predict_proba(q)
          type is(mlp_classifier)
            expected_prob=head%predict_proba(q)
          end select
          prob=clf%predict_proba(q)
          do column=1,size(expected_prob,2)
            do row=1,size(expected_prob,1)
              if(ieee_is_finite(expected_prob(row,column)))then
                call require(abs(prob(output)%values(row,column)-expected_prob(row,column))<1.e-13_dp, &
                  'independent CSR probability head')
              else
                call require(ieee_is_nan(prob(output)%values(row,column)).and. &
                  ieee_is_nan(expected_prob(row,column)),'independent CSR nonfinite probability')
              end if
            end do
          end do
        end if
        deallocate(head)
      end do
      call require(clf%score(q,labels)==1,'CSR classifier subset score')
      if(probability)then
        prob=clf%predict_proba(q)
        call require(size(prob(1)%classes)==2.and.size(prob(2)%classes)==3,'CSR ragged class lists')
        call require(all(prob(1)%classes==[-7,11]).and.all(prob(2)%classes==[0,4,8]),'CSR class labels')
        do output=1,2
          do row=1,size(prob(output)%values,1)
            if(all(ieee_is_finite(prob(output)%values(row,:)))) &
              call require(abs(sum(prob(output)%values(row,:))-1)<1.e-13_dp,'finite CSR probabilities normalize')
          end do
        end do
      end if
    end do
    x=stored
  end subroutine
end program
