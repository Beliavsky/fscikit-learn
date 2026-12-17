program test_adaboost_streams
 use sklearn,only:dp,adaboost_classifier,adaboost_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(adaboost_classifier)::bc
 type(adaboost_regressor)::br
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state)::r,s
 real(dp)::x(21,2),y(21),w(21),discard,left,right
 integer::labels(21),storage,role,repeat,i,seed
 do i=1,21
  x(i,:)=[real(i,dp),real(mod(i,3),dp)];labels(i)=merge(-7,9,i<=10)
 end do
 y=3;w=1;w(:2)=0;a=csr_from_dense(x);c=csc_from_csr(a)
 bc%n_estimators=6;br%n_estimators=6;bc%random_state=-1;br%random_state=-1
 do role=0,1
  do storage=0,2
   call r%seed(42);discard=r%normal();s=r
   do repeat=1,2
    select case(storage)
    case(0)
     if(role==0)then
      call bc%fit(x,labels,w,random_state=r)
     else
      call br%fit(x,y,w,random_state=r)
     end if
    case(1)
     if(role==0)then
      call bc%fit(a,labels,w,random_state=r)
     else
      call br%fit(a,y,w,random_state=r)
     end if
    case(2)
     if(role==0)then
      call bc%fit(c,labels,w,random_state=r)
     else
      call br%fit(c,y,w,random_state=r)
     end if
    end select
    seed=s%integer_index(2147483647)
    if(role==1)then
     do i=1,21
      discard=s%uniform()
     end do
     call require(br%n_estimators_==1,'perfect AdaBoost.R2 terminates after one member')
    else
     call require(bc%n_estimators_==1,'perfect SAMME terminates after one member')
    end if
    call require(r%raw_uint32()==s%raw_uint32(),'AdaBoost exact early-stop raw stream count')
    left=r%uniform();right=s%uniform();call require(left==right,'AdaBoost uniform continuation')
    left=r%normal();right=s%normal();call require(left==right,'AdaBoost Gaussian cache continuation')
   end do
  end do
 end do
 print *,'AdaBoost dense/CSR/CSC borrowed streams: PASS'
end program
